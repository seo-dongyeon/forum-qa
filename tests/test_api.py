"""게시판 기본 기능 테스트. 실행: python -m pytest -q

매 테스트마다 임시 폴더에 새 DB를 만들어 seed를 넣으므로 forum.db는 건드리지 않는다.
"""
import pytest

from app import create_app
from seed_data import SEED_POSTS


@pytest.fixture
def client(tmp_path):
    app = create_app(database=str(tmp_path / "test.db"))
    return app.test_client()


def test_seed_has_30_or_more_posts(client):
    data = client.get("/api/posts").get_json()
    assert data["total"] == len(SEED_POSTS) >= 30
    first = data["posts"][0]
    assert {"id", "title", "author", "tags", "created_at", "comment_count"} <= first.keys()


def test_list_is_newest_first_and_paged(client):
    page1 = client.get("/api/posts").get_json()["posts"]
    page2 = client.get("/api/posts?page=2").get_json()["posts"]
    dates = [p["created_at"] for p in page1 + page2]
    assert dates == sorted(dates, reverse=True)
    assert len(page1) == 10 and page1[0]["id"] != page2[0]["id"]


def test_filter_by_tag_search_and_open(client):
    tagged = client.get("/api/posts?tag=malloc").get_json()["posts"]
    assert tagged and all("malloc" in p["tags"] for p in tagged)

    found = client.get("/api/posts?q=alarm-priority").get_json()
    assert found["total"] >= 3  # 중복 탐지 시연용 묶음 A

    open_posts = client.get("/api/posts?status=open").get_json()["posts"]
    assert open_posts and all(p["comment_count"] == 0 for p in open_posts)


def test_get_post_detail_and_404(client):
    post = client.get("/api/posts/1").get_json()
    assert post["title"] and post["body"] and isinstance(post["comments"], list)
    res = client.get("/api/posts/9999")
    assert res.status_code == 404 and "error" in res.get_json()


def test_create_post_cleans_tags(client):
    res = client.post("/api/posts", json={
        "title": "  새 질문  ", "body": "본문", "author": "테스터", "tags": "PintOS, #thread, pintos, ",
    })
    assert res.status_code == 201
    post = res.get_json()
    assert post["title"] == "새 질문"
    assert post["tags"] == ["pintos", "thread"]  # 소문자화·# 제거·중복 제거
    assert client.get("/api/posts").get_json()["posts"][0]["id"] == post["id"]


@pytest.mark.parametrize("payload", [
    {"title": "", "body": "b", "author": "a"},
    {"title": "t", "body": "   ", "author": "a"},
    {"title": "t", "body": "b"},
    {"title": "t" * 101, "body": "b", "author": "a"},
    {"title": "t", "body": "b", "author": "a", "tags": "a,b,c,d"},
    {"title": "t", "body": "b", "author": "a", "tags": 3},
])
def test_create_post_rejects_bad_input(client, payload):
    res = client.post("/api/posts", json=payload)
    assert res.status_code == 400 and res.get_json()["error"]


def test_create_post_requires_json(client):
    res = client.post("/api/posts", data="title=x")
    assert res.status_code == 400


def test_add_comment(client):
    open_id = client.get("/api/posts?status=open").get_json()["posts"][0]["id"]
    res = client.post(f"/api/posts/{open_id}/comments", json={"author": "코치", "body": "답변"})
    assert res.status_code == 201
    post = client.get(f"/api/posts/{open_id}").get_json()
    assert post["comment_count"] == 1 and post["comments"][0]["body"] == "답변"

    assert client.post("/api/posts/9999/comments", json={"author": "a", "body": "b"}).status_code == 404
    assert client.post(f"/api/posts/{open_id}/comments", json={"author": "a"}).status_code == 400


def test_pages_render_and_escape_html(client):
    assert client.get("/").status_code == 200
    assert client.get("/?tag=pintos&q=alarm&status=open").status_code == 200
    assert client.get("/write").status_code == 200
    assert client.get("/posts/9999").status_code == 404

    pid = client.post("/api/posts", json={
        "title": "<script>alert(1)</script>", "body": "x", "author": "a",
    }).get_json()["id"]
    html = client.get(f"/posts/{pid}").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html  # Jinja 자동 이스케이프
    assert "&lt;script&gt;" in html
