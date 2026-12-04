"""Recommenders on the top 1,000 FPL squads, and a 'players as stocks' risk/return board.

By hand: user-based and item-based collaborative filtering (cosine), matrix factorisation (implicit ALS),
leave-one-out precision@k / hit-rate@k; per-player mean, volatility, Sharpe-style ratio, max drawdown,
and a covariance-based squad risk.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def load():
    b = json.load(gzip.open(DATA / "fpl_bootstrap.json.gz"))
    teams = {t["id"]: t["short_name"] for t in b["teams"]}
    players = pd.DataFrame([{"id": e["id"], "name": e["web_name"], "team": teams[e["team"]], "pos": POS[e["element_type"]],
                             "price": e["now_cost"] / 10, "owned_pct": float(e["selected_by_percent"]),
                             "form": float(e["form"]), "points": e["total_points"]} for e in b["elements"]]).set_index("id")
    picks = json.load(gzip.open(DATA / "fpl_top_picks.json.gz"))
    hist = json.load(gzip.open(DATA / "fpl_histories.json.gz"))
    H = pd.DataFrame([{"id": int(k), "gw": r["round"], "points": r["total_points"], "minutes": r["minutes"], "value": r["value"] / 10}
                      for k, v in hist.items() for r in v])
    H = H.groupby(["id", "gw"], as_index=False).agg(points=("points", "sum"), minutes=("minutes", "sum"), value=("value", "last"))
    return players, picks, H


def matrix(picks, players):
    managers = list(picks["picks"])
    items = sorted({p for v in picks["picks"].values() for p in v})
    ix = {p: i for i, p in enumerate(items)}
    R = np.zeros((len(managers), len(items)))
    for u, m in enumerate(managers):
        for p in picks["picks"][m]:
            R[u, ix[p]] = 1
    return R, managers, np.array(items)


# ---------------------------------------------------------------- recommenders: score every item for every user
def cosine(A):
    n = np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
    return (A / n) @ (A / n).T


def popularity(R):
    return np.tile(R.mean(0), (len(R), 1))


def user_cf(R, k=50):
    S = cosine(R); np.fill_diagonal(S, 0)
    out = np.zeros_like(R)
    for u in range(len(R)):
        nb = np.argsort(S[u])[::-1][:k]
        out[u] = S[u, nb] @ R[nb] / (S[u, nb].sum() + 1e-12)
    return out


def item_cf(R):
    S = cosine(R.T); np.fill_diagonal(S, 0)
    return R @ S                                     # score(u, i) = Σ_j∈squad sim(i, j)


def als(R, k=12, lam=0.1, alpha=20, iters=10, seed=0):
    """Implicit ALS (Hu, Koren, Volinsky 2008): confidence C = 1 + αR, preference P = R."""
    rng = np.random.default_rng(seed)
    nu, ni = R.shape
    U, V = rng.normal(0, .1, (nu, k)), rng.normal(0, .1, (ni, k))
    C = 1 + alpha * R
    I = lam * np.eye(k)
    for _ in range(iters):
        VtV = V.T @ V
        for u in range(nu):
            cu = C[u]
            A = VtV + (V.T * (cu - 1)) @ V + I
            U[u] = np.linalg.solve(A, (V.T * cu) @ R[u])
        UtU = U.T @ U
        for i in range(ni):
            ci = C[:, i]
            A = UtU + (U.T * (ci - 1)) @ U + I
            V[i] = np.linalg.solve(A, (U.T * ci) @ R[:, i])
    return U @ V.T


def leave_one_out(R, scorer, k=10, seed=0, pos=None):
    """Hide one random player from each squad; hit-rate@k = was it in the top k (excluding players still owned and,
    if pos is given, players in other positions: the squad has an open slot in one position); precision@k = hits / k."""
    rng = np.random.default_rng(seed)
    Rt = R.copy(); held = []
    for u in range(len(R)):
        i = rng.choice(np.flatnonzero(R[u])); Rt[u, i] = 0; held.append(i)
    S = scorer(Rt)
    S[Rt > 0] = -np.inf
    if pos is not None:
        S[pos[None, :] != pos[np.array(held)][:, None]] = -np.inf
    top = np.argsort(-S, axis=1)[:, :k]
    hits = np.array([held[u] in top[u] for u in range(len(R))])
    return {"hit_rate": float(hits.mean()), "precision": float(hits.mean() / k)}


# ---------------------------------------------------------------- players as stocks
def board(H, players, min_minutes=600):
    P = H.pivot(index="gw", columns="id", values="points").fillna(0)
    mins = H.groupby("id").minutes.sum()
    keep = mins[mins >= min_minutes].index
    P = P[keep]
    stats = pd.DataFrame({"mean": P.mean(), "vol": P.std(ddof=1)})
    stats["sharpe"] = (stats["mean"] - P.mean(axis=1).mean()) / stats["vol"]      # excess over the average player's GW
    cum = P.cumsum(); exp = np.outer(np.arange(1, len(P) + 1), stats["mean"].to_numpy())
    dev = cum.to_numpy() - exp                                              # running points vs a steady earner
    dd = []
    for j in range(dev.shape[1]):
        peak = np.maximum.accumulate(dev[:, j]); dd.append(float((peak - dev[:, j]).max()))
    stats["max_drawdown"] = dd
    V = H.pivot(index="gw", columns="id", values="value")[keep].ffill()
    stats["price_change"] = (V.iloc[-1] - V.iloc[0]).to_numpy()
    return stats.join(players), P


def squad_risk(P, squad):
    """Expected points per GW and its standard deviation for a squad (all 15 counted), from the covariance matrix."""
    cols = [p for p in squad if p in P.columns]
    S = P[cols].cov().to_numpy()
    w = np.ones(len(cols))
    var = w @ S @ w
    indep = np.diag(S).sum()
    return {"players": len(cols), "mean": float(P[cols].sum(1).mean()), "sd": float(np.sqrt(var)),
            "sd_if_independent": float(np.sqrt(indep)), "diversification": float(np.sqrt(indep / var))}
