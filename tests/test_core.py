import numpy as np
import pandas as pd

from fplrec.core import als, cosine, item_cf, leave_one_out, popularity, squad_risk, user_cf


def toy():
    # two 'clubs' of managers who own disjoint sets of players
    R = np.zeros((40, 8))
    R[:20, :4] = 1; R[20:, 4:] = 1
    return R


def test_cf_beats_popularity_when_tastes_differ():
    R = toy()
    pop = leave_one_out(R, popularity, k=1)["hit_rate"]
    for f in (user_cf, item_cf, lambda R_: als(R_, k=2, iters=5)):
        assert leave_one_out(R, f, k=1)["hit_rate"] >= pop
    assert leave_one_out(R, user_cf, k=1)["hit_rate"] == 1.0


def test_cosine_diagonal_is_one():
    assert np.allclose(np.diag(cosine(toy())), 1)


def test_correlated_squads_are_riskier():
    rng = np.random.default_rng(0)
    base = rng.normal(5, 3, 200)
    P = pd.DataFrame({1: base + rng.normal(0, 1, 200), 2: base + rng.normal(0, 1, 200), 3: rng.normal(5, 3, 200)})
    together, apart = squad_risk(P, [1, 2]), squad_risk(P, [1, 3])
    assert together["sd"] > apart["sd"] and together["diversification"] < 1
