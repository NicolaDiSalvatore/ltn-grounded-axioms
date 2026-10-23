"""Generate the missing general_hypernyms_count.joblib file."""
"""Generate the missing general_hypernyms_count.joblib file."""
import sqlite3
import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "assertions.db"
OUT_PATH = PROJECT_ROOT / "data" / "general_hypernyms_count.joblib"

hypernyms = set()
chunk_size = 100000

conn = sqlite3.connect(str(DB_PATH))
cur = conn.cursor()

cur.execute("SELECT MIN(rowid), MAX(rowid) FROM conceptnet")
min_rid, max_rid = cur.fetchone()
total_rows = max_rid - min_rid + 1
print(f"Total rowid range: {min_rid} - {max_rid} ({total_rows} rows)")

lower = min_rid
while lower <= max_rid:
    upper = lower + chunk_size
    cur.execute(
        "SELECT end, relation FROM conceptnet WHERE rowid BETWEEN ? AND ?",
        (lower, upper)
    )
    rows = cur.fetchall()
    for end, relation in rows:
        if relation == '/r/IsA' and end.startswith('/c/en/'):
            hypernyms.add(end)
    lower = upper + 1
    print(f"Scanned rowid up to {upper} ({100*(upper-min_rid)/total_rows:.1f}%), found {len(hypernyms)} unique English hypernyms")

cur.close()
conn.close()

print(f"Total unique English hypernyms: {len(hypernyms)}")
df = pd.DataFrame(sorted(hypernyms), columns=["Hypernyms"])
joblib.dump(df, OUT_PATH)
print(f"Saved to {OUT_PATH}")
