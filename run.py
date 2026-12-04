"""Rebuild everything: python run.py   (data/*.json.gz from fetch.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fplrec.core import als, board, item_cf, leave_one_out, load, matrix, popularity, squad_risk, user_cf

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN, PURPLE = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e", "#c08cff"
PC = {"GK": GREEN, "DEF": BLUE, "MID": ORANGE, "FWD": PURPLE}
plt.rcParams.update({"font.family": "DejaVu Sans"})
SHAPE = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


def main():
    pl, pk, H = load()
    R, managers, items = matrix(pk, pl)
    pos = pl.loc[items, "pos"].to_numpy()
    res = {"gameweek": pk["gw"], "managers": len(managers), "players_owned": int(len(items)),
           "players_in_game": int(len(pl))}

    # how concentrated is the elite? the template
    own = pd.Series(R.mean(0), index=items).sort_values(ascending=False)
    template = []
    for pid in own.index:
        if sum(pl.pos[t] == pl.pos[pid] for t in template) < SHAPE[pl.pos[pid]]:
            template.append(int(pid))
    res["template"] = [{"name": pl.name[p], "team": pl.team[p], "pos": pl.pos[p], "price": pl.price[p],
                        "top1000_owned": round(float(own[p]), 3), "overall_owned": pl.owned_pct[p] / 100} for p in template]
    overlap = R[:, [list(items).index(p) for p in template]].sum(1)
    res["template_overlap"] = {"mean_players_in_common": float(overlap.mean()), "min": int(overlap.min()), "max": int(overlap.max())}

    # recommenders, leave-one-out, with the open slot's position known
    scorers = {"Popularity (most-owned)": popularity, "User-based CF (50 nearest squads)": user_cf,
               "Item-based CF (cosine)": item_cf, "Matrix factorisation (implicit ALS, 12 factors)": lambda R_: als(R_, k=12, iters=8)}
    res["recommenders"] = {n: {f"@{k}": leave_one_out(R, f, k=k, pos=pos) for k in (1, 3, 5, 10)} for n, f in scorers.items()}

    # suggestions for a template owner, by position: item-CF scores for players outside the template
    T = np.zeros(len(items)); T[[list(items).index(p) for p in template]] = 1
    S = item_cf(np.vstack([R, T]))[-1]
    sug = {}
    for ps in SHAPE:
        cand = [(items[i], S[i]) for i in np.argsort(-S) if pos[i] == ps and items[i] not in template][:3]
        sug[ps] = [{"name": pl.name[c], "team": pl.team[c], "price": pl.price[c], "score": round(float(s), 2)} for c, s in cand]
    res["suggestions_for_template"] = sug

    # players as stocks
    st, P = board(H, pl)
    res["board"] = {"players": int(len(st)), "gameweeks": int(len(P)),
                    "best_sharpe": st.sort_values("sharpe", ascending=False).head(8)[["name", "team", "pos", "price", "mean", "vol", "sharpe", "max_drawdown"]].round(2).to_dict("records"),
                    "most_volatile": st.sort_values("vol", ascending=False).head(5)[["name", "team", "mean", "vol"]].round(2).to_dict("records"),
                    "steadiest_6plus": st[st["mean"] >= 5].sort_values("vol").head(5)[["name", "team", "mean", "vol"]].round(2).to_dict("records"),
                    "deepest_drawdown": st.sort_values("max_drawdown", ascending=False).head(5)[["name", "team", "mean", "max_drawdown"]].round(2).to_dict("records")}
    # correlation: teammates vs everyone else
    C = P.corr(); team = pl.team.reindex(P.columns).to_numpy()
    iu = np.triu_indices(len(C), 1); same = team[iu[0]] == team[iu[1]]
    res["correlation"] = {"teammates": float(np.nanmean(C.to_numpy()[iu][same])), "different_teams": float(np.nanmean(C.to_numpy()[iu][~same]))}
    # squad risk: the template vs a 'stacked' squad vs a spread one, all built from the board
    res["squad_risk"] = {"template": squad_risk(P, template)}
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    figures(st, template, own, res)
    print(json.dumps({k: res[k] for k in ("template_overlap", "recommenders", "correlation", "squad_risk")}, indent=1, default=float))


def figures(st, template, own, res):
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=NAVY); ax.set_facecolor(NAVY)
    for p, c in PC.items():
        m = st.pos == p
        ax.scatter(st.vol[m], st["mean"][m], s=12 + 260 * own.reindex(st.index[m]).fillna(0), color=c, alpha=.7, lw=0, label=p)
    lab = pd.concat([st.sort_values("sharpe", ascending=False).head(10), st[st.index.isin(template)]]).drop_duplicates()
    for i, r in lab.iterrows():
        ax.annotate(r["name"], (r.vol, r["mean"]), xytext=(5, 4), textcoords="offset points", color=INK, fontsize=8.5)
    xs = np.linspace(0, st.vol.max(), 10)
    for sr in (.25, .5, .75):
        ax.plot(xs, st["mean"].mean() * 0 + P_MEAN[0] + sr * xs, color=GREY, lw=.8, ls=":")
        ax.text(xs[-1], P_MEAN[0] + sr * xs[-1], f" Sharpe {sr}", color=GREY, fontsize=8, va="center")
    ax.set_xlabel("Volatility: SD of points per gameweek", color=GREY); ax.set_ylabel("Return: mean points per gameweek", color=GREY)
    ax.tick_params(colors=GREY); [s.set_color(GREY) for s in ax.spines.values()]
    ax.legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, title="bubble = owned by the top 1,000", title_fontsize=8)
    ax.set_title("FPL players as stocks: return against risk", color=INK, loc="left", fontsize=15)
    fig.tight_layout(); fig.savefig(FIG / "risk_return.png", dpi=150, facecolor=NAVY); plt.close(fig)

    rec = res["recommenders"]; ks = ["@1", "@3", "@5", "@10"]
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=NAVY); ax.set_facecolor(NAVY)
    for (n, v), c in zip(rec.items(), [GREY, ORANGE, BLUE, GREEN]):
        ax.plot(ks, [v[k]["hit_rate"] for k in ks], "-o", color=c, label=n, lw=2.2)
    ax.set_ylabel("hit rate: the hidden player is in the top k", color=GREY); ax.tick_params(colors=GREY)
    [s.set_color(GREY) for s in ax.spines.values()]
    ax.legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, fontsize=9)
    ax.set_title("Hide one player from each top-1,000 squad: who finds it?", color=INK, loc="left", fontsize=14)
    fig.tight_layout(); fig.savefig(FIG / "recommenders.png", dpi=150, facecolor=NAVY); plt.close(fig)


P_MEAN = [0.0]

if __name__ == "__main__":
    pl_, pk_, H_ = load()
    from fplrec.core import board as _b
    _, P_ = _b(H_, pl_)
    P_MEAN[0] = float(P_.mean(axis=1).mean())
    main()
