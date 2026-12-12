"""RAG 뼈대 테스트 (지금 바로 통과해야 하는 것들). 실행: python -m pytest tests/test_rag.py -q

TODO(Yeon) 부분을 쓰지 않아도 통과한다. 목표 테스트는 tests/test_rag_todo.py.
"""
import pytest

import db
import rag
from llm import LLMError


# ---------- 문서 만들기 ----------

def test_build_document_has_title_tags_body_comments():
    post = {"title": "fork 질문", "body": "두 번 찍혀요", "tags": ["os", "c"],
            "comments": [{"author": "코치K", "body": "버퍼 때문"}]}
    doc = rag.build_document(post)
    assert doc.splitlines()[0] == "제목: fork 질문"
    assert "태그: os, c" in doc and "본문: 두 번 찍혀요" in doc
    assert "- 코치K: 버퍼 때문" in doc


def test_build_document_without_tags_and_comments():
    doc = rag.build_document({"title": "t", "body": "b", "tags": [], "comments": []})
    assert doc == "제목: t\n본문: b"


# ---------- chunk ----------

def test_short_text_is_one_chunk():
    assert rag.split_chunks("짧은 글", size=10, overlap=3) == ["짧은 글"]
    assert rag.split_chunks("   ", size=10, overlap=3) == []


def test_long_text_is_split_with_overlap():
    text = "0123456789ABCDEF"
    assert rag.split_chunks(text, size=10, overlap=3) == ["0123456789", "789ABCDEF"]


def test_chunks_respect_size_and_cover_text():
    text = "".join(f"{i:03d}번째 줄입니다.\n" for i in range(40))
    chunks = rag.split_chunks(text, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0].startswith("000") and chunks[-1].endswith("039번째 줄입니다.")
    # 줄바꿈 우선으로 잘랐으면 각 조각은 줄 하나를 통째로 끝낸다
    assert all(c.endswith("입니다.") for c in chunks)


def test_second_chunk_repeats_title():
    post = {"title": "긴 글", "body": "가" * 700, "tags": [], "comments": []}
    chunks = rag.chunk_post(post)
    assert len(chunks) >= 3
    assert chunks[0].startswith("제목: 긴 글")
    assert all(c.startswith("제목: 긴 글\n(이어서) ") for c in chunks[1:])


# ---------- 색인 ----------

def test_sync_index_embeds_only_changed_posts(app, fake_llm):
    with app.app_context():
        conn = db.get_db()

        first = rag.sync_index(conn)
        assert first["embedded_posts"] == 32 and first["removed_posts"] == 0
        assert len(fake_llm.embed_calls) == 1  # 전부 모아서 한 번에 보냈다
        items = rag.load_index(conn)
        assert len(items) == first["embedded_chunks"]
        assert {i["post_id"] for i in items} == set(range(1, 33))
        assert isinstance(items[0]["vector"], list)

        # 아무것도 안 바뀌면 다시 임베딩하지 않는다
        assert rag.sync_index(conn)["embedded_posts"] == 0
        assert len(fake_llm.embed_calls) == 1

        # 댓글이 달린 글 하나만 다시 임베딩
        db.create_comment(5, "테스터", "새 댓글")
        assert rag.sync_index(conn)["embedded_posts"] == 1
        assert any("새 댓글" in i["text"] for i in rag.load_index(conn) if i["post_id"] == 5)

        # 지워진 글은 색인에서도 빠진다
        with conn:
            conn.execute("DELETE FROM posts WHERE id = 32")
        assert rag.sync_index(conn)["removed_posts"] == 1
        assert all(i["post_id"] != 32 for i in rag.load_index(conn))


def test_sync_index_keeps_old_index_when_embed_fails(app, fake_llm, monkeypatch):
    with app.app_context():
        conn = db.get_db()
        rag.sync_index(conn)
        before = len(rag.load_index(conn))

        def broken(*_a, **_k):
            raise LLMError("rate_limit", "한도 초과")
        monkeypatch.setattr(rag.llm, "embed", broken)
        db.create_comment(5, "테스터", "새 댓글")
        try:
            rag.sync_index(conn)
        except LLMError:
            pass
        assert len(rag.load_index(conn)) == before


# ---------- 검색어 재작성 ----------
# 가짜 임베딩은 KEYWORDS에 있는 단어만 센다. "레이지로드"는 KEYWORDS에 없어서 영벡터(어떤 글과도 0점)다.
# 재작성으로 "lazy"가 붙어야 lazy load 글(#12, #31)이 잡힌다 = 실제로 겪은 문제를 작게 재현한 것.

def test_rewrite_finds_transliterated_term(app, fake_llm):
    fake_llm.rewrite = "레이지로드 lazy load 페이지 폴트"
    with app.app_context():
        result = rag.retrieve(db.get_db(), "레이지로드가 뭐야", k=4)
    assert result["queries"] == ["레이지로드가 뭐야", "레이지로드 lazy load 페이지 폴트"]
    # 원래 질문만으로는 lazy load 글이 0점이었다. 재작성 덕분에 상위에 올라오고 문턱도 넘는다.
    assert {12, 31} <= {h["post_id"] for h in result["hits"]}
    assert result["hits"][0]["post_id"] in (12, 31)
    assert result["hits"][0]["score"] >= rag.MIN_SCORE
    assert result["hits"][0]["matched_by"] == "rewritten"
    # 원래 질문과 재작성 질의를 한 번의 embed 호출로 같이 보낸다(색인용 호출 1번 + 질문용 1번)
    assert fake_llm.embed_calls[-1] == ["레이지로드가 뭐야", "레이지로드 lazy load 페이지 폴트"]


def test_score_is_max_of_question_and_rewrite(app, fake_llm):
    # 재작성이 쓸모없게 나와도(가짜 임베딩에선 KEYWORDS가 없어 영벡터 = 모든 글과 0점)
    # 원래 질문으로 잘 찾던 글은 그대로 찾는다. max라서 원래 점수가 살아남기 때문.
    fake_llm.rewrite = "엉뚱한 단어"
    with app.app_context():
        conn = db.get_db()
        hits = rag.search(conn, "fork 후 printf 버퍼", k=4)
    assert {9, 26} <= {h["post_id"] for h in hits[:3]}
    assert hits[0]["matched_by"] == "question"


def test_rewrite_failure_falls_back_to_question(app, fake_llm, monkeypatch):
    def broken(*_a, **_k):
        raise LLMError("rate_limit", "한도 초과")
    monkeypatch.setattr(rag.llm, "generate", broken)
    with app.app_context():
        result = rag.retrieve(db.get_db(), "fork 후 printf 버퍼", k=4)
    assert result["queries"] == ["fork 후 printf 버퍼"]   # 재작성 없이 원래 질문만
    assert result["hits"] and result["hits"][0]["post_id"] in (9, 26)
    assert fake_llm.embed_calls[-1] == ["fork 후 printf 버퍼"]


@pytest.mark.parametrize("raw, expected", [
    ("레이지로드 lazy load", "레이지로드 lazy load"),
    ('"레이지로드 lazy load"\n설명: 이건 ...', "레이지로드 lazy load"),  # 따옴표·둘째 줄 제거
    ("레이지로드가 뭐야", None),                                          # 그대로면 재작성 의미 없음
])
def test_rewrite_query_cleans_output(fake_llm, raw, expected):
    fake_llm.rewrite = raw
    assert rag.rewrite_query("레이지로드가 뭐야") == expected


def test_ask_returns_search_query(app, fake_llm):
    fake_llm.rewrite = "fork printf 버퍼 stdout buffer"
    data = app.test_client().post("/api/rag/ask", json={"question": "fork 후 printf 버퍼"}).get_json()
    assert data["search_query"] == "fork printf 버퍼 stdout buffer"
    assert all("matched_by" in r for r in data["retrieved"])


# ---------- 프롬프트 규칙 ----------

def test_build_prompt_allows_partial_answers():
    hits = [{"post_id": 33, "title": "정글 수료식 언제냐",
             "text": "제목: 정글 수료식 언제냐\n본문: 수료식 몇시임?\n댓글:\n- 나코치아니다: 2시에 할 예정임",
             "score": 0.7}]
    system, prompt = rag.build_prompt("수료식 날짜 언제야?", hits)
    assert "일부만" in system and "자료에 없" in system       # 아는 부분만 답하고 모르는 부분은 밝히기
    assert "전혀 관련 내용이 없을 때만" in system             # 근거 없음 문장은 마지막 수단



def test_ask_api_validates_input(app, fake_llm):
    client = app.test_client()
    assert client.post("/api/rag/ask", json={}).status_code == 400
    assert client.post("/api/rag/ask", json={"question": "   "}).status_code == 400
    assert client.post("/api/rag/ask", json={"question": "가" * 501}).status_code == 400
    assert client.post("/api/rag/ask", json={"question": "q", "k": 0}).status_code == 400
    assert client.post("/api/rag/ask", json={"question": "q", "k": "3"}).status_code == 400
    assert fake_llm.embed_calls == []  # 검증에서 막히면 LLM은 부르지 않는다


def test_ask_api_reports_llm_errors(app, monkeypatch):
    def no_key(*_a, **_k):
        raise LLMError("no_key", ".env에 GEMINI_API_KEY가 없어.")
    monkeypatch.setattr(rag.llm, "embed", no_key)
    res = app.test_client().post("/api/rag/ask", json={"question": "fork"})
    assert res.status_code == 503
    assert "GEMINI_API_KEY" in res.get_json()["error"]


def test_assistant_page_renders(app):
    res = app.test_client().get("/assistant")
    assert res.status_code == 200
    assert "AI 도우미" in res.get_data(as_text=True)
