"""TODO(Yeon) 목표 테스트. 실행: python -m pytest tests/test_rag_todo.py -q

rag.py의 cosine_similarity, top_k, build_prompt를 채우면 전부 통과해야 한다.
채우기 전에는 NotImplementedError로 실패하는 게 정상이다.
"""
import math

import pytest

import rag

# ---------- 1. cosine_similarity ----------

@pytest.mark.parametrize("a, b, expected", [
    ([1, 0], [1, 0], 1.0),
    ([1, 0], [0, 1], 0.0),
    ([1, 2], [2, 4], 1.0),     # 길이는 달라도 방향이 같다
    ([1, 0], [-1, 0], -1.0),
    ([1, 1], [1, 0], 1 / math.sqrt(2)),
    ([0, 0], [1, 0], 0.0),     # 영벡터
])
def test_cosine_similarity(a, b, expected):
    assert rag.cosine_similarity(a, b) == pytest.approx(expected)


def test_cosine_similarity_rejects_different_lengths():
    with pytest.raises(ValueError):
        rag.cosine_similarity([1, 2], [1, 2, 3])


# ---------- 2. top_k ----------

ITEMS = [
    {"id": "a", "vector": [1, 0]},
    {"id": "b", "vector": [0, 1]},
    {"id": "c", "vector": [1, 1]},
]


def test_top_k_orders_by_score():
    result = rag.top_k([1, 0], ITEMS, 2)
    assert [item["id"] for _score, item in result] == ["a", "c"]
    assert result[0][0] == pytest.approx(1.0)
    assert result[1][0] == pytest.approx(1 / math.sqrt(2))
    assert result[0][1] is ITEMS[0]  # 복사본이 아니라 같은 객체


def test_top_k_edge_cases():
    assert len(rag.top_k([1, 0], ITEMS, 10)) == 3
    assert rag.top_k([1, 0], [], 3) == []
    tie = [{"id": "x", "vector": [1, 0]}, {"id": "y", "vector": [2, 0]}]
    assert len(rag.top_k([1, 0], tie, 2)) == 2  # 동점이어도 에러 없이


# ---------- 3. build_prompt ----------

HITS = [
    {"post_id": 9, "title": "fork 하고 나니 printf가 두 번 출력돼요",
     "text": "제목: fork 하고 나니 printf가 두 번 출력돼요\n댓글:\n- 코치K: stdout 버퍼", "score": 0.83},
    {"post_id": 26, "title": "fork() 뒤에 출력이 중복되는 현상 질문",
     "text": "제목: fork() 뒤에 출력이 중복되는 현상 질문\n본문: ...", "score": 0.71},
]


def test_build_prompt_shape():
    result = rag.build_prompt("printf가 왜 두 번 나와?", HITS)
    assert isinstance(result, tuple) and len(result) == 2
    system, prompt = result
    assert isinstance(system, str) and system.strip()
    assert isinstance(prompt, str) and prompt.strip()


def test_build_prompt_contains_question_and_evidence():
    system, prompt = rag.build_prompt("printf가 왜 두 번 나와?", HITS)
    assert "printf가 왜 두 번 나와?" in prompt
    for h in HITS:
        assert f"#{h['post_id']}" in prompt or f"#{h['post_id']:03d}" in prompt, "글 번호가 없어"
        assert h["title"] in prompt, "제목이 없어"
        assert h["text"] in prompt, "chunk 본문이 없어"


def test_build_prompt_tells_what_to_say_without_evidence():
    system, prompt = rag.build_prompt("printf가 왜 두 번 나와?", HITS)
    assert rag.NO_EVIDENCE_ANSWER in system + prompt


# ---------- 4. 전체 흐름 (가짜 LLM) ----------

def test_ask_end_to_end(app, fake_llm):
    res = app.test_client().post("/api/rag/ask", json={"question": "fork 후 printf 버퍼"})
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert data["grounded"] is True
    assert data["answer"] == fake_llm.answer
    ids = [s["id"] for s in data["sources"]]
    assert 9 in ids and 26 in ids                      # fork 중복 질문 묶음
    assert len(fake_llm.generate_calls) == 1
    prompt, system = fake_llm.generate_calls[0]
    assert "fork 후 printf 버퍼" in prompt


def test_ask_without_evidence_skips_llm(app, fake_llm):
    res = app.test_client().post("/api/rag/ask", json={"question": "정글 수료식 날짜 언제야?"})
    data = res.get_json()
    assert res.status_code == 200
    assert data["grounded"] is False and data["sources"] == []
    assert data["answer"] == rag.NO_EVIDENCE_ANSWER
    assert fake_llm.generate_calls == []               # 근거가 없으면 생성 모델을 안 부른다


def test_ask_when_model_says_no_evidence(app, fake_llm):
    fake_llm.answer = rag.NO_EVIDENCE_ANSWER
    data = app.test_client().post("/api/rag/ask", json={"question": "fork 후 printf"}).get_json()
    assert data["grounded"] is False and data["sources"] == []
