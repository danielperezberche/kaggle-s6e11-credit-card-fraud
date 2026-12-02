# Credit Card Fraud Detection — Kaggle Playground S6E11

My first Kaggle competition: predicting fraudulent credit card transactions (ROC-AUC).
I went from **0.9452 to 0.9505 CV** in 15 controlled experiments, making every decision on
cross-validation rather than on the public leaderboard, and **climbed 366 places** when the private
leaderboard was revealed.

| | Score |
|---|---|
| Final CV (5-fold OOF ROC-AUC) | **0.95052** |
| Public leaderboard | 0.95108 |
| Private leaderboard (final) | **0.94807** |
| Final rank | **1,121 / 3,768 teams (top 30%)**, up 366 from 1,487 on the public LB |

📓 Kaggle notebook: [S6E11 | Digit-Key Target Encoding + GLM Boost](https://www.kaggle.com/code/danny2393/s6e11-digit-key-target-encoding-glm-boost)

## The problem
- ~700,000 synthetic transactions; only **~1.7% are fraud** (heavily imbalanced).
- Metric: ROC-AUC, which rewards ranking frauds above non-frauds, so no resampling was needed.

## Approach

**1. A validation I could trust.** 5-fold stratified CV (same folds for every model), tracking
out-of-fold (OOF) AUC. CV and public LB moved together throughout (e.g. 0.94780 vs 0.94786),
so I decided on CV only.

**2. Simple trees beat complex ones.** LightGBM with **4 leaves** outperformed 7, 15 and 31 leaves.

**3. The big win: target encoding of exact values and digit keys.** The data is synthetic, and the
generator leaves signal in the *exact* value of a number, its integer part, its cents and its
leading digits. Each becomes a category, target-encoded **inside each fold** (with inner
cross-fitting) to avoid leakage.

**4. GLM boost.** A regularised logistic regression on the encodings gives a starting point
(`init_score`), and 4-leaf LightGBM only learns what the linear model misses.

**5. Blend.** 3 LightGBM seeds + CatBoost (depth 4), weights chosen on OOF (0.9 / 0.1).

## Experiment log

Each experiment changes **one thing** and is kept only if OOF AUC improves.

| # | Change | OOF AUC | Public LB | Kept? |
|---|---|---|---|---|
| 1 | Baseline LightGBM (63 leaves) | 0.94521 | 0.94632 | — |
| 2 | `num_leaves=7`, lr 0.03 | 0.94707 | | ✅ |
| 3 | `num_leaves=15` | 0.94681 | | ❌ |
| 4 | `num_leaves=4` | 0.94768 | 0.94783 | ✅ |
| 5 | + frequency features | 0.94780 | 0.94786 | ✅ (small) |
| 6 | lr 0.02, 10k trees | 0.94765 | | ❌ |
| 7 | Risk-flag count / flag combination | 0.94772 / 0.94779 | | ❌ |
| 8 | Blend with CatBoost (0.8 / 0.2) | 0.94787 | | ✅ |
| 9 | CatBoost depth 4 | 0.94790 | 0.94788 | ✅ |
| 10 | 3 LightGBM seeds | 0.94795 | 0.94792 | ✅ |
| 11 | **Target encoding of exact values** | **0.94897** | 0.94907 | ✅ **+0.0010** |
| 12 | Exact values as CatBoost categories | 0.94897 | 0.94915 | ➖ neutral |
| 13 | **Digit keys** (integer part, cents, tens, decimals, leading digits) | **0.95026** | 0.95111 | ✅ **+0.0013** |
| 14 | Joint keys (column pairs) | 0.95025 | 0.95101 | ❌ |
| 15 | **GLM boost** | **0.95052** | 0.95108 | ✅ +0.0003 |

## What I learned
- **Past a point, only features move the needle.** Simpler trees gave a solid early jump (+0.0025),
  but after that tuning only added ten-thousandths. Target encoding + digit keys then added +0.0023
  when the model seemed to have plateaued.
- **Change one thing at a time.** Several "good ideas" (column pairs, risk-flag counts, lower
  learning rate) did not help, and I would not have known if I had changed them together.
- **Trust your CV, not the public leaderboard.** The public LB used only 20% of the test data. Deciding on
  CV moved me **up 366 places** at the private reveal, while teams that tuned to the public LB dropped.
  One top public notebook (0.955) trained no model: it blended other notebooks' CSV files and applied
  hand-tuned thresholds fitted to the public LB.
- **Learn from honest, documented work.** The digit-key and GLM-boost ideas came from a public
  write-up that justified every decision with CV ([kabartay/playground-series-s6e11](https://github.com/kabartay/playground-series-s6e11)).
  I re-implemented them myself and measured them on my own validation.

## Tech stack
Python · pandas · scikit-learn (TargetEncoder, LogisticRegression) · LightGBM · CatBoost · Kaggle Notebooks

## About me
Industrial Engineer & MBA with 10+ years in supply chain and production planning, now moving into
machine learning for operations (demand forecasting, planning). The way I ran these experiments
(measure, change one variable, keep what works) is the same PDCA loop I used on the shop floor.

[LinkedIn](https://www.linkedin.com/in/daniel-perez-berche-4b6ab088/) · [Kaggle](https://www.kaggle.com/danny2393) · [GitHub](https://github.com/danielperezberche)
