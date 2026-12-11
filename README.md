# forum-qa

크래프톤 정글 SW-AI Lab 16주차 과제 **AI 응용 게시판 도우미**.
스터디 Q&A 게시판(Sundown Q&A) 위에 RAG·MCP·Agent 기능을 단계별로 얹는다.

## 진행 상황

| 단계 | 내용 | 상태 |
| --- | --- | --- |
| Day 1 | 게시판 기본(목록·상세·작성·댓글, seed 32개) | ✅ |
| Day 2 | LLM(Gemini) 연결, RAG 준비 | ⏳ |
| Day 3 | RAG 질의응답(AI 도우미) | ⏳ |
| Day 4 | MCP tool | ⏳ |
| Day 5 | Agent + 글쓰기 "AI로 점검" 통합 | ⏳ |

## 실행

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /  macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5000
```

처음 실행하면 `forum.db`가 없으므로 스키마를 만들고 seed 글을 자동으로 넣는다.
DB를 처음 상태로 되돌리려면 `python seed.py` (직접 쓴 글도 지워짐).

테스트: `python -m pytest -q`

## 구조

```
app.py          Flask 앱: 화면 라우트 + JSON API + 입력 검증
db.py           SQLite 접근 함수(list_posts, get_post, create_post, create_comment …)
schema.sql      테이블: posts, post_tags, comments
seed_data.py    seed 게시글 32개 (중복 탐지 시연용 유사 글 묶음 포함)
seed.py         DB 초기화 + seed 입력
templates/      Jinja 템플릿 (base, list, detail, write, 사이드바·배지 조각)
static/         board.css(시안 스타일), api.js(fetch 공용), detail.js, write.js
tests/          API·화면 테스트 (pytest)
```

## API

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| GET | `/api/posts?tag=&q=&status=open&page=` | 글 목록(최신순, 10개씩) |
| GET | `/api/posts/<id>` | 글 상세 + 댓글 |
| POST | `/api/posts` | 글 작성 `{title, body, author, tags}` |
| POST | `/api/posts/<id>/comments` | 댓글 작성 `{author, body}` |

잘못된 입력은 `400 {"error": "..."}`, 없는 글은 `404 {"error": "..."}`.
로그인은 없고 닉네임만 받는다.
