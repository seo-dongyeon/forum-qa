"""DB를 새로 만들고 seed 글을 넣는다.

    python seed.py          # forum.db를 지우고 다시 채움(작성한 글도 사라짐)

app.py는 DB 파일이 없을 때만 이 seed()를 자동으로 부른다.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import db
from seed_data import SEED_POSTS

FMT = "%Y-%m-%d %H:%M:%S"


def seed(database):
    conn = db.connect(database)
    try:
        db.init_db(conn)  # 테이블을 지우고 다시 만든다
        for p in SEED_POSTS:
            post_id = db.create_post(
                p["title"], p["body"], p["author"], p["tags"],
                created_at=p["created_at"], conn=conn,
            )
            # 댓글 시각: 글 작성 40분 뒤부터 40분 간격
            base = datetime.strptime(p["created_at"], FMT)
            for i, (author, body) in enumerate(p["comments"], start=1):
                db.create_comment(
                    post_id, author, body,
                    created_at=(base + timedelta(minutes=40 * i)).strftime(FMT), conn=conn,
                )
    finally:
        conn.close()
    return len(SEED_POSTS)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("forum.db"))
    n = seed(target)
    print(f"{target}: seed 글 {n}개를 넣었어.")
