# Treat your FPL team like a stock portfolio

**What a manager (or a club's recruitment team) would do with this:** two tools.

1. **A recommender** learnt from the 1,000 best FPL squads. It answers "managers like you also own…", and it's tested the way recommender papers test, by hiding a player and seeing who finds it.
2. **A risk/return board.** It treats every player as a stock: mean points per gameweek is the return, the spread of those points is the risk. Then it measures how teammates move together, which is what makes "triple-up" stacks risky.

## Data

The [FPL API](https://fantasy.premierleague.com/api/bootstrap-static/) (`fetch.py`):

- the squads of the top 1,000 managers in the overall league at gameweek 13;
- all 677 players;
- every player's gameweek-by-gameweek points, minutes and price.

## Method (`fplrec/core.py`)

- **The user-item matrix:** 1,000 managers × 190 owned players, binary (implicit feedback).
- **Recommenders, all by hand:**
  - **Popularity:** the most-owned player. This is the baseline.
  - **User-based CF:** cosine similarity between squads; score each player by the 50 most similar squads.
  - **Item-based CF:** cosine similarity between players; score(i) = Σ over the squad of sim(i, j).
  - **Matrix factorisation:** implicit ALS (Hu, Koren and Volinsky 2008) with 12 factors, confidence 1 + 20·r and L2 regularisation.
- **Evaluation:** leave one out.
  - Hide one random player from every squad, and tell the recommender which position has the open slot.
  - Then hit-rate@k (was the hidden player in the top k?) and precision@k (hits / k).
- **The board:** for the 207 players with 600+ minutes:
  - the mean and SD of gameweek points;
  - a Sharpe-style ratio, (mean − the average player's mean) / SD;
  - the maximum drawdown of cumulative points against a steady earner;
  - price change;
  - the correlation of gameweek points between teammates and between non-teammates;
  - squad risk from the full covariance matrix.

## Results (`python run.py`)

![Risk and return](figures/risk_return.png)

**The elite converge on a template:**
- A top-1,000 squad shares **9.5 of its 15 players** on average with the 15 most-owned picks (a valid 2-5-5-3).
- Haaland is in 97% of them, against 76% overall.
- The rest of the template is Rogers, Van Hecke, Groß, Wirtz, Tavernier, De Cuyper, N. Jackson, Muharemović, Kinsky and others.

**So popularity is hard to beat:**

| Recommender | hit@1 | hit@3 | hit@5 | hit@10 |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 41.4% | 71.9% | 85.5% | 92.9% |
| **User-based CF** | **46.4%** | **78.0%** | **87.8%** | 93.1% |
| Item-based CF | 42.6% | 73.6% | 86.1% | 93.4% |
| Implicit ALS (12 factors) | 37.5% | 70.7% | 79.5% | 87.0% |

- User-based CF adds 5 points at hit@1: managers who share your differentials tell you your next one.
- Matrix factorisation loses to popularity. With 190 items and a template this strong, there isn't much latent structure to find. The unit test shows ALS winning easily when tastes really differ.

**Suggestions for a template owner** (item-CF, by position): Verbruggen (GK), Calafiori and Jacquet (DEF), Barnes and Palmer (MID), Evanilson and Isak (FWD).

**The board:**
- **Best risk-adjusted returns:**

  | Player | Mean per GW | SD | Sharpe-style ratio |
  | --- | ---: | ---: | ---: |
  | Haaland | 6.9 | 4.0 | 0.91 |
  | Evanilson | 5.9 | 3.0 | 0.86 |
  | Muharemović | 5.2 | 2.8 | 0.68 |
  | Tavernier | 5.9 | 4.1 | 0.66 |
  | Wirtz | 5.9 | 4.1 | 0.65 |

- **Most volatile:** B. Fernandes (SD 6.2 for a mean of 4.0) and Groß (5.6).
- **Deepest drawdown:** Tarkowski, 23 points behind a steady earner at his worst.

**Teammates move together:**
- The average correlation of gameweek points is **+0.19 between teammates** and **−0.01 between players from different clubs**.
- The top-1,000 template's points have an SD of 17.3 a gameweek, against 15.6 if its players were independent (diversification ratio 0.90). The stacks add risk for no extra mean.

## Limitations

- **One snapshot:** top-1,000 squads at one gameweek. Squads also carry history, so "who owns whom" lags form.
- **Short series:** 13 gameweeks, so SDs and correlations are noisy, and the board should be read in bands, not ranks.
- **Rebuild before you use it:** for the gameweek 17 deadline (19 December), re-run `fetch.py` that morning.

## What's next

The plan is to turn this from a one-off analysis into a small recommendation service.

- [ ] **Run the tests on every push** with GitHub Actions. *Done when* the badge is on this page and green.
- [ ] **Collect more than one snapshot.** Everything here is 1,000 squads from a single gameweek. *Done when* `fetch.py` stores each gameweek, and the evaluation predicts next week's transfers instead of a hidden player.
- [ ] **Split the results by popularity.** The template players make the averages look good. *Done when* hit@k is reported separately for popular and rarely owned players.
- [ ] **Serve it.** An API that takes a squad and returns ranked suggestions with a reason for each. *Done when* it answers in under 50 ms at the 95th percentile on a laptop, and the README shows how that was measured.
- [ ] **Move the nearest-neighbour search to Rust.** *Done when* it returns the same players as the Python version, with a benchmark at 1,000 and 100,000 squads.
- [ ] **Say when it doesn't know.** *Done when* unusual squads get the popularity list and are told so.
- [ ] Add a licence.

## Rebuild

```
pip install -r requirements.txt
python fetch.py && python run.py && pytest
```
