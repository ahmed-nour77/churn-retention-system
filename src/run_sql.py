"""
Run every query in sql/analysis_queries.sql against data/churn.db,
print the results, and save each one to outputs/sql_results/<name>.csv

Run from the project root:
    python src/run_sql.py
    python src/run_sql.py 03        (only queries whose name contains "03")
"""
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"
SQL_PATH = ROOT / "sql" / "analysis_queries.sql"
OUT_DIR = ROOT / "outputs" / "sql_results"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def parse(sql_text):
    """Split the file into a setup part (views) and named queries."""
    parts = re.split(r"^-- name:\s*", sql_text, flags=re.MULTILINE)
    setup, queries = parts[0], []
    for block in parts[1:]:
        name, _, body = block.partition("\n")
        q = re.search(r"^-- question:\s*(.+)$", body, flags=re.MULTILINE)
        queries.append((name.strip(), q.group(1).strip() if q else "", body.strip()))
    return setup, queries


def main():
    if not DB_PATH.exists():
        sys.exit("data/churn.db not found - run: python src/generate_data.py")
    only = sys.argv[1] if len(sys.argv) > 1 else None

    setup, queries = parse(SQL_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(setup)

    for name, question, body in queries:
        if only and only not in name:
            continue
        df = pd.read_sql(body, con)
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print("=" * 90)
        print(f"{name}  |  {question}")
        print("-" * 90)
        print(df.head(25).to_string(index=False))
        if len(df) > 25:
            print(f"... {len(df) - 25} more rows in outputs/sql_results/{name}.csv")
        print()
    con.close()
    print(f"Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()