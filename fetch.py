"""Day 18 data: FPL bootstrap, the top 1,000 managers' squads this gameweek, and every player's gameweek history."""
import gzip, json
from pathlib import Path
import requests
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
A = "https://fantasy.premierleague.com/api/"
b = requests.get(A + "bootstrap-static/", timeout=60).json()
gw = next(e["id"] for e in b["events"] if e["is_current"])
ids = [x["entry"] for p in range(1, 21) for x in requests.get(A + "leagues-classic/314/standings/", params={"page_standings": p}, timeout=60).json()["standings"]["results"]]
picks = {i: [p["element"] for p in requests.get(A + f"entry/{i}/event/{gw}/picks/", timeout=60).json()["picks"]] for i in ids}
hist = {e["id"]: requests.get(A + f"element-summary/{e['id']}/", timeout=60).json()["history"] for e in b["elements"]}
for name, obj in (("fpl_bootstrap", b), ("fpl_top_picks", {"gw": gw, "picks": picks}), ("fpl_histories", hist)):
    json.dump(obj, gzip.open(OUT / f"{name}.json.gz", "wt"))
