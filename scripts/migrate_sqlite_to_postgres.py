"""
One-time copy of local SQLite data (students, attendance, users) into PostgreSQL.

Usage:
    $env:DATABASE_URL="postgresql://USER:PASS@HOST/DB?sslmode=require"
    python scripts/migrate_sqlite_to_postgres.py data/attendance.db
"""

import os
import sqlite3
import sys
from sqlalchemy import text

src_path = sys.argv[1] if len(sys.argv) > 1 else "data/attendance.db"
url = os.environ["DATABASE_URL"]
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql+psycopg2://", 1)
elif url.startswith("postgresql://"):
    url = url.replace("postgresql://", "postgresql+psycopg2://", 1)

os.environ["DATABASE_URL"] = url
from module6.database import get_engine, init_db
import module9.models  # noqa: F401  registers users table

eng = get_engine(url)
init_db(eng)

src = sqlite3.connect(src_path)
src.row_factory = sqlite3.Row
order = ["students", "users", "attendance"]  # parents before children

with eng.begin() as pg:
    for table in order:
        try:
            rows = src.execute(f"SELECT * FROM {table}").fetchall()
        except sqlite3.Error:
            print(f"skip {table}: not in sqlite file")
            continue
        if not rows:
            print(f"{table}: 0 rows")
            continue
        cols = rows[0].keys()
        pk = {"students": "student_id", "users": "id", "attendance": "attendance_id"}[table]
        sql = text(
            f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join(':' + c for c in cols)}) "
            f"ON CONFLICT ({pk}) DO NOTHING"
        )
        for r in rows:
            d = dict(r)
            if table == "users":
                d["is_active"] = bool(d.get("is_active", 1))
            pg.execute(sql, d)
        print(f"{table}: copied {len(rows)} rows")

    for table, col in [("users", "id"), ("attendance", "attendance_id")]:
        pg.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}','{col}'), "
                f"COALESCE((SELECT MAX({col}) FROM {table}), 1))"
            )
        )
print("done")
