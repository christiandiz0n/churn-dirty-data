"""Run every query in queries.sql against the database and print each result as a table."""
import pathlib
import re
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lib import connect

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)
text = (pathlib.Path(__file__).parent / "queries.sql").read_text()

# each query starts at a "-- Q<n>: title" line and runs to the next one
blocks = re.split(r"^-- (Q\d+: .*)$", text, flags=re.M)[1:]
with connect() as conn:
    for title, sql in zip(blocks[::2], blocks[1::2]):
        df = pd.read_sql(sql.strip().rstrip(";"), conn)
        print(f"{title}\n{df.to_string(index=False)}\n")
