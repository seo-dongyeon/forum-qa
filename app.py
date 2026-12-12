"""게시판 Flask 앱 (Day 1: 목록·상세·작성·댓글, Day 3: AI 도우미 RAG).

구조
- 화면 라우트(/, /posts/<id>, /write): Jinja 템플릿으로 HTML을 서버에서 그린다.
- API 라우트(/api/...): JSON을 주고받는다. 글 작성·댓글 작성 폼은 JS fetch로 이 API를 부른다.
  나중에 RAG·MCP·Agent도 같은 API/db 함수를 재사용한다.

실행: python app.py  →  http://127.0.0.1:5000
"""
import math
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

import db
import rag
import seed
from llm import LLMError

BASE_DIR = Path(__file__).resolve().parent

# 입력 제한(화면 maxlength와 같은 값)
LIMITS = {"title": 100, "body": 5000, "author": 20, "comment": 2000, "question": 500}
MAX_TAGS = 3
MAX_TAG_LEN = 20
PER_PAGE = 10


def create_app(database=None):
    app = Flask(__name__)
    app.config["DATABASE"] = database or str(BASE_DIR / "forum.db")
    app.json.ensure_ascii = False  # JSON 응답에서 한글을 \uXXXX로 바꾸지 않음
    app.teardown_appcontext(db.close_db)

    # DB 파일이 없으면 처음 한 번 스키마 + seed 데이터를 넣는다.
    if not Path(app.config["DATABASE"]).exists():
        seed.seed(app.config["DATABASE"])

    register_filters(app)
    register_pages(app)
    register_api(app)
    return app


# ---------- 입력 검증 ----------

class ValidationError(Exception):
    pass


def clean_text(data, key, limit, label):
    """문자열 필드를 꺼내 공백을 정리하고 빈 값·길이 초과를 막는다."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label}을(를) 입력해 줘.")
    value = value.strip()
    if len(value) > limit:
        raise ValidationError(f"{label}은(는) {limit}자 이하로 써 줘.")
    return value


def clean_tags(raw):
    """"a, b, c" 문자열이나 ["a","b"] 리스트 둘 다 받아서 정리된 리스트로."""
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, list):
        raise ValidationError("태그 형식이 잘못됐어.")
    tags = []
    for t in raw:
        if not isinstance(t, str):
            raise ValidationError("태그 형식이 잘못됐어.")
        t = t.strip().lstrip("#").lower()
        if t and t not in tags:  # 빈 칸·중복 제거, 순서 유지
            tags.append(t)
    if len(tags) > MAX_TAGS:
        raise ValidationError(f"태그는 {MAX_TAGS}개까지만 달 수 있어.")
    if any(len(t) > MAX_TAG_LEN for t in tags):
        raise ValidationError(f"태그 하나는 {MAX_TAG_LEN}자 이하로 써 줘.")
    return tags


def error(message, status=400):
    return jsonify({"error": message}), status


# ---------- 템플릿 필터 ----------

def register_filters(app):
    @app.template_filter("date")
    def fmt_date(value, with_time=False):
        """'2026-12-10 14:30:00' → '2026.12.10' (with_time이면 ' 14:30'까지)."""
        dt = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        return dt.strftime("%Y.%m.%d %H:%M" if with_time else "%Y.%m.%d")

    @app.template_filter("no")
    def fmt_no(value):
        return f"#{value:03d}"


# ---------- 화면 ----------

def read_list_args():
    """목록 화면·API가 같이 쓰는 쿼리스트링 파싱."""
    tag = request.args.get("tag", "").strip() or None
    q = request.args.get("q", "").strip() or None
    status = "open" if request.args.get("status") == "open" else None
    page = request.args.get("page", 1, type=int)
    return tag, q, status, max(page, 1)


def register_pages(app):
    @app.get("/")
    def post_list():
        tag, q, status, page = read_list_args()
        posts, total = db.list_posts(tag=tag, q=q, status=status, page=page, per_page=PER_PAGE)
        return render_template(
            "list.html",
            posts=posts,
            total=total,
            page=page,
            pages=max(1, math.ceil(total / PER_PAGE)),
            tag=tag,
            q=q or "",
            status=status,
            stats=db.board_stats(),
        )

    @app.get("/posts/<int:post_id>")
    def post_detail(post_id):
        post = db.get_post(post_id)
        if post is None:
            abort(404)
        return render_template("detail.html", post=post, stats=db.board_stats(), limits=LIMITS)

    @app.get("/write")
    def post_write():
        return render_template("write.html", limits=LIMITS, max_tags=MAX_TAGS)

    @app.get("/assistant")
    def assistant():
        return render_template("assistant.html", limits=LIMITS, k=rag.DEFAULT_K, min_score=rag.MIN_SCORE)

    @app.errorhandler(404)
    def not_found(_e):
        if request.path.startswith("/api/"):
            return error("요청한 대상을 찾을 수 없어.", 404)
        return render_template("404.html"), 404


# ---------- API ----------

def register_api(app):
    @app.get("/api/posts")
    def api_list_posts():
        tag, q, status, page = read_list_args()
        posts, total = db.list_posts(tag=tag, q=q, status=status, page=page, per_page=PER_PAGE)
        return jsonify({"posts": posts, "total": total, "page": page, "per_page": PER_PAGE})

    @app.get("/api/posts/<int:post_id>")
    def api_get_post(post_id):
        post = db.get_post(post_id)
        if post is None:
            return error("글을 찾을 수 없어.", 404)
        return jsonify(post)

    @app.post("/api/posts")
    def api_create_post():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON 본문이 필요해.")
        try:
            title = clean_text(data, "title", LIMITS["title"], "제목")
            body = clean_text(data, "body", LIMITS["body"], "본문")
            author = clean_text(data, "author", LIMITS["author"], "닉네임")
            tags = clean_tags(data.get("tags"))
        except ValidationError as e:
            return error(str(e))
        post_id = db.create_post(title, body, author, tags)
        return jsonify(db.get_post(post_id)), 201

    @app.post("/api/posts/<int:post_id>/comments")
    def api_create_comment(post_id):
        if db.get_post(post_id) is None:
            return error("글을 찾을 수 없어.", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON 본문이 필요해.")
        try:
            author = clean_text(data, "author", LIMITS["author"], "닉네임")
            body = clean_text(data, "body", LIMITS["comment"], "답변")
        except ValidationError as e:
            return error(str(e))
        return jsonify(db.create_comment(post_id, author, body)), 201

    @app.post("/api/rag/ask")
    def api_rag_ask():
        """요청: {"question": "...", "k": 4(선택)}  →  응답: rag.ask()의 딕셔너리 그대로."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON 본문이 필요해.")
        try:
            question = clean_text(data, "question", LIMITS["question"], "질문")
        except ValidationError as e:
            return error(str(e))
        k = data.get("k", rag.DEFAULT_K)
        # bool은 int의 하위 타입이라(True == 1) 따로 막는다.
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= rag.MAX_K:
            return error(f"k는 1~{rag.MAX_K} 사이 정수여야 해.")

        try:
            return jsonify(rag.ask(db.get_db(), question, k))
        except NotImplementedError as e:
            # TODO(Yeon) 함수가 아직 비어 있을 때. 501 = 서버에 기능이 아직 없음.
            return error(f"아직 구현 전인 부분이 있어: {e}", 501)
        except LLMError as e:
            # 한도 초과는 429 그대로, 나머지(키 없음·타임아웃·API 오류)는 "외부 서비스 문제"라 503.
            status = 429 if e.kind == "rate_limit" else 503
            return error(e.message, status)


if __name__ == "__main__":
    # 모듈 import만으로 DB가 만들어지지 않도록 여기서 생성한다(테스트는 임시 DB를 넘김).
    create_app().run(debug=True)
