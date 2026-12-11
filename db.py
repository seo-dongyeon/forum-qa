"""SQLite 접근 계층.

라우트(app.py)는 SQL을 모르고, 여기 함수만 부른다.
나중에 RAG·MCP tool(search_posts, get_post 등)도 이 함수들을 그대로 재사용할 수 있게
"딕셔너리를 돌려주는 함수"로 통일했다.
"""
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import current_app, g

KST = timezone(timedelta(hours=9))
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


# ---------- 연결 관리 ----------

def connect(database):
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row            # row["title"]처럼 이름으로 접근
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite는 기본값이 OFF
    return conn


def get_db():
    """요청 하나 동안 같은 연결을 재사용한다(g에 저장)."""
    if "db" not in g:
        g.db = connect(current_app.config["DATABASE"])
    return g.db


def close_db(_exc=None):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db(conn):
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


def now_kst():
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


# ---------- 조회 ----------

def _tags_by_post(conn, post_ids):
    """글 id 목록 → {id: [태그...]}. 글마다 따로 쿼리하지 않고 한 번에 가져온다."""
    if not post_ids:
        return {}
    marks = ",".join("?" * len(post_ids))
    rows = conn.execute(
        f"SELECT post_id, tag FROM post_tags WHERE post_id IN ({marks}) ORDER BY rowid",
        post_ids,
    ).fetchall()
    result = {pid: [] for pid in post_ids}
    for r in rows:
        result[r["post_id"]].append(r["tag"])
    return result


def list_posts(tag=None, q=None, status=None, page=1, per_page=10):
    """목록 조회. 필터 조건을 WHERE 절 조각으로 하나씩 쌓는다.

    status="open" 이면 댓글이 하나도 없는 글(답변대기)만.
    반환: (글 딕셔너리 리스트, 조건에 맞는 전체 개수)
    """
    conn = get_db()
    where, params = [], []
    if tag:
        where.append("p.id IN (SELECT post_id FROM post_tags WHERE tag = ?)")
        params.append(tag)
    if q:
        where.append("(p.title LIKE ? OR p.body LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    if status == "open":
        where.append("NOT EXISTS (SELECT 1 FROM comments c WHERE c.post_id = p.id)")
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    total = conn.execute(f"SELECT COUNT(*) FROM posts p {where_sql}", params).fetchone()[0]

    rows = conn.execute(
        f"""
        SELECT p.id, p.title, p.author, p.created_at,
               (SELECT COUNT(*) FROM comments c WHERE c.post_id = p.id) AS comment_count
        FROM posts p
        {where_sql}
        ORDER BY p.created_at DESC, p.id DESC
        LIMIT ? OFFSET ?
        """,
        params + [per_page, (page - 1) * per_page],
    ).fetchall()

    posts = [dict(r) for r in rows]
    tags = _tags_by_post(conn, [p["id"] for p in posts])
    for p in posts:
        p["tags"] = tags[p["id"]]
    return posts, total


def get_post(post_id):
    """글 하나 + 태그 + 댓글(오래된 순). 없으면 None."""
    conn = get_db()
    row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
    if row is None:
        return None
    post = dict(row)
    post["tags"] = _tags_by_post(conn, [post_id])[post_id]
    post["comments"] = [
        dict(c)
        for c in conn.execute(
            "SELECT id, author, body, created_at FROM comments WHERE post_id = ? ORDER BY id",
            (post_id,),
        )
    ]
    post["comment_count"] = len(post["comments"])  # 목록과 같은 키로 맞춰 배지 템플릿을 공유
    return post


def board_stats():
    """사이드바·배너용 집계: 전체/답변대기 수, 댓글 많은 글, 많이 쓰인 태그."""
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    open_count = conn.execute(
        "SELECT COUNT(*) FROM posts p WHERE NOT EXISTS "
        "(SELECT 1 FROM comments c WHERE c.post_id = p.id)"
    ).fetchone()[0]
    hot = conn.execute(
        """
        SELECT p.id, p.title, COUNT(c.id) AS comment_count
        FROM posts p JOIN comments c ON c.post_id = p.id
        GROUP BY p.id ORDER BY comment_count DESC, p.id DESC LIMIT 4
        """
    ).fetchall()
    top_tags = conn.execute(
        "SELECT tag, COUNT(*) AS n FROM post_tags GROUP BY tag ORDER BY n DESC, tag LIMIT 8"
    ).fetchall()
    return {
        "total": total,
        "open": open_count,
        "hot": [dict(r) for r in hot],
        "top_tags": [r["tag"] for r in top_tags],
    }


# ---------- 쓰기 ----------

def create_post(title, body, author, tags, created_at=None, conn=None):
    """글 + 태그를 한 트랜잭션으로 저장하고 새 id를 돌려준다.

    conn을 넘기면 그 연결을 쓴다(seed 스크립트용). 안 넘기면 요청의 연결.
    """
    conn = conn or get_db()
    with conn:  # 블록이 정상 종료되면 commit, 예외면 rollback
        cur = conn.execute(
            "INSERT INTO posts (title, body, author, created_at) VALUES (?, ?, ?, ?)",
            (title, body, author, created_at or now_kst()),
        )
        post_id = cur.lastrowid
        conn.executemany(
            "INSERT OR IGNORE INTO post_tags (post_id, tag) VALUES (?, ?)",
            [(post_id, t) for t in tags],
        )
    return post_id


def create_comment(post_id, author, body, created_at=None, conn=None):
    conn = conn or get_db()
    with conn:
        cur = conn.execute(
            "INSERT INTO comments (post_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (post_id, author, body, created_at or now_kst()),
        )
    row = conn.execute(
        "SELECT id, author, body, created_at FROM comments WHERE id = ?", (cur.lastrowid,)
    ).fetchone()
    return dict(row)
