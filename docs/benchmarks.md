# Benchmarks

`make bench` reruns everything here in about 21 minutes. Tables are generated from `results/*.json` by `python -m bench.report`, and CI fails if they differ.

**Everything on this page is simulated, and every dollar uses assumed prices.** It describes payments we invented. It is no estimate of real fraud losses.

## How to read it

- 20 worlds (seeds 1 to 20), each with about 150,000 payments. Days 0 to 44 are a warm-up; days 45 to 149 are measured.
- All scores were made at the time, by the model of that week, and are judged against the true labels that only the generator knows.
- `±` is a 95% t-interval over worlds. Paired differences compare the same world with itself, and p comes from a paired t-test. There is no correction for the number of comparisons.
- **Recall at 1% FPR** reads the threshold from the test days themselves. It describes ranking and is not a threshold anyone could have used. The costs use thresholds chosen on past days only.
- **Expected ÷ actual** is the sum of the model's probabilities divided by the number of frauds. 1 is right; 0.5 means it expects half of the fraud. **Calibration error** is the same gap measured in 20 groups and added up, as a share of all fraud. 0 is right.
- **Cost** is per 1,000 payments: amount plus $15 for a missed fraud, $5 per review, and $5 more when the customer was honest.

## Where and when

<!-- table:runs -->
| File | Date (UTC) | Commit | Time | Load average |
| --- | ---: | ---: | ---: | ---: |
| `results/models.json` | 2026-12-24 00:41 | `5f276f6` | 47 s | 3.9 → 5.1 |
| `results/delay.json` | 2026-12-24 00:48 | `5f276f6` | 409 s | 4.8 → 8.4 |
| `results/selective.json` | 2026-12-24 00:53 | `5f276f6` | 337 s | 8.1 → 5.9 |
| `results/drift.json` | 2026-12-24 00:57 | `5f276f6` | 241 s | 5.9 → 7.6 |
| `results/capacity.json` | 2026-12-24 01:02 | `eaa2d39` | 244 s | 7.6 → 4.8 |
<!-- end -->

Apple M4, 10 cores, 16 GB, Python 3.13.5, NumPy 2.5.5, scikit-learn 1.10.0, three workers with one thread each. Other projects were running on the same machine, as the load averages show. That affects the times and nothing else, because every result is seeded.

## 1. Models

Each model runs its own replay and learns from its own reviews.

<!-- table:models-quality -->
| Condition | PR-AUC | Recall at 1% FPR | Expected ÷ actual | Calibration error | Frauds caught | Value stopped | Reviews a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient boosting | 0.70 ± 0.02 | 0.83 ± 0.01 | 0.50 ± 0.02 | 0.52 ± 0.02 | 57% ± 2 | 76% ± 2 | 6.4 ± 0.4 |
| Logistic regression | 0.49 ± 0.02 | 0.67 ± 0.02 | 0.41 ± 0.02 | 0.63 ± 0.02 | 46% ± 2 | 67% ± 2 | 6.7 ± 0.4 |
| Fixed rules | 0.21 ± 0.02 | 0.30 ± 0.01 | 0.32 ± 0.02 | 0.70 ± 0.02 | 16% ± 2 | 23% ± 1 | 2.4 ± 0.2 |
<!-- end -->

<!-- table:models-cost -->
| Condition | Cost per 1,000 | of which missed fraud | of which reviews | Paired difference | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient boosting | $365 ± 15 | $322 | $43 | reference | – |
| Logistic regression | $499 ± 17 | $449 | $50 | +$133 ± 17 | under 0.001 |
| Fixed rules | $1,024 ± 37 | $1,005 | $19 | +$659 ± 39 | under 0.001 |
<!-- end -->

The rules were written for the fraud of the first 90 days and never learn. They are a simple baseline and not a tuned rule set.

**The same decisions with other prices.** Decisions were made with the assumed prices; only the bill changes.

<!-- table:prices -->
| Prices | Gradient boosting | Logistic regression | Fixed rules |
| --- | ---: | ---: | ---: |
| assumed prices | $365 ± 15 | $499 ± 17 | $1,024 ± 37 |
| reviews cost 4 times as much | $495 ± 16 | $648 ± 16 | $1,080 ± 39 |
| missed fraud costs its amount only | $320 ± 14 | $442 ± 16 | $935 ± 35 |
<!-- end -->

## 2. Label delay

The delay is the mean time until a customer reports a missed fraud. Reported means up to 90% for large amounts and less for small ones, so even with no delay some labels never come. The last row gives every true label the next morning.

<!-- table:delay-quality -->
| Condition | PR-AUC | Recall at 1% FPR | Expected ÷ actual | Calibration error | Frauds caught | Value stopped | Reviews a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21 days | 0.70 ± 0.02 | 0.83 ± 0.01 | 0.50 ± 0.02 | 0.52 ± 0.02 | 57% ± 2 | 76% ± 2 | 6.4 ± 0.4 |
| 0 days | 0.76 ± 0.01 | 0.88 ± 0.01 | 0.82 ± 0.01 | 0.21 ± 0.01 | 73% ± 1 | 86% ± 1 | 10.6 ± 0.3 |
| 7 days | 0.74 ± 0.01 | 0.87 ± 0.01 | 0.62 ± 0.01 | 0.41 ± 0.01 | 66% ± 2 | 83% ± 1 | 7.8 ± 0.3 |
| 45 days | 0.64 ± 0.02 | 0.79 ± 0.01 | 0.41 ± 0.03 | 0.61 ± 0.03 | 48% ± 3 | 69% ± 2 | 5.4 ± 0.4 |
| 90 days | 0.58 ± 0.02 | 0.73 ± 0.02 | 0.34 ± 0.02 | 0.69 ± 0.02 | 40% ± 2 | 63% ± 3 | 4.8 ± 0.3 |
| 21 days, ignore the last 21 | 0.60 ± 0.02 | 0.75 ± 0.01 | 0.43 ± 0.02 | 0.58 ± 0.02 | 51% ± 2 | 70% ± 2 | 7.0 ± 0.4 |
| 21 days, always fill the queue | 0.75 ± 0.01 | 0.86 ± 0.01 | 0.65 ± 0.01 | 0.35 ± 0.01 | 71% ± 1 | 77% ± 1 | 16.9 ± 0.1 |
| every label, next morning | 0.81 ± 0.01 | 0.90 ± 0.01 | 0.93 ± 0.01 | 0.13 ± 0.01 | 79% ± 1 | 86% ± 1 | 11.0 ± 0.3 |
<!-- end -->

<!-- table:delay-cost -->
| Condition | Cost per 1,000 | of which missed fraud | of which reviews | Paired difference | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21 days | $365 ± 15 | $322 | $43 | reference | – |
| 0 days | $272 ± 13 | $193 | $79 | −$93 ± 15 | under 0.001 |
| 7 days | $295 ± 9 | $240 | $55 | −$71 ± 12 | under 0.001 |
| 45 days | $456 ± 23 | $419 | $37 | +$90 ± 17 | under 0.001 |
| 90 days | $529 ± 37 | $496 | $33 | +$164 ± 32 | under 0.001 |
| 21 days, ignore the last 21 | $452 ± 22 | $400 | $52 | +$86 ± 20 | under 0.001 |
| 21 days, always fill the queue | $446 ± 16 | $303 | $143 | +$81 ± 22 | under 0.001 |
| every label, next morning | $272 ± 15 | $191 | $81 | −$93 ± 19 | under 0.001 |
<!-- end -->

- Ranking suffers (PR-AUC 0.76 to 0.58), and calibration suffers more (0.82 to 0.34).
- **Ignoring the most recent 21 days did not help.** The labels are more complete, but the model learns about new fraud three weeks later.
- **Filling the queue** gives the model more labels and a better PR-AUC, yet costs more: it stops about the same money and checks many more honest customers.
- Knowing every label the next morning is not cheaper than a delay of 0 days, although ranking and calibration are better. We did not look into why.

## 3. Selective labels

No customer reports anything, so a label exists only where somebody looked.

<!-- table:selective-quality -->
| Condition | PR-AUC | Recall at 1% FPR | Expected ÷ actual | Calibration error | Frauds caught | Value stopped | Reviews a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reviews and reports | 0.70 ± 0.02 | 0.83 ± 0.01 | 0.50 ± 0.02 | 0.52 ± 0.02 | 57% ± 2 | 76% ± 2 | 6.4 ± 0.4 |
| reviews only, unknown = honest, 0% random | 0.32 ± 0.03 | 0.46 ± 0.03 | 0.18 ± 0.02 | 0.84 ± 0.02 | 20% ± 2 | 42% ± 4 | 3.0 ± 0.3 |
| reviews only, unknown = honest, 10% random | 0.34 ± 0.03 | 0.47 ± 0.02 | 0.19 ± 0.03 | 0.83 ± 0.02 | 22% ± 3 | 44% ± 4 | 5.1 ± 0.4 |
| reviews only, unknown = honest, 30% random | 0.36 ± 0.03 | 0.49 ± 0.02 | 0.21 ± 0.02 | 0.82 ± 0.02 | 24% ± 2 | 47% ± 4 | 9.4 ± 0.4 |
| reviews only, reviewed rows, 0% random | 0.34 ± 0.04 | 0.38 ± 0.05 | 5.68 ± 1.06 | 4.68 ± 1.06 | 54% ± 2 | 71% ± 2 | 14.1 ± 0.6 |
| reviews only, reviewed rows, 10% random | 0.24 ± 0.04 | 0.37 ± 0.03 | 0.83 ± 0.23 | 0.99 ± 0.15 | 32% ± 3 | 54% ± 3 | 9.4 ± 0.6 |
| reviews only, reviewed rows, 30% random | 0.32 ± 0.03 | 0.46 ± 0.03 | 0.82 ± 0.17 | 0.76 ± 0.10 | 35% ± 2 | 55% ± 3 | 12.8 ± 0.6 |
| reviews and reports, 10% random | 0.70 ± 0.01 | 0.84 ± 0.01 | 0.50 ± 0.02 | 0.52 ± 0.02 | 57% ± 2 | 76% ± 2 | 8.4 ± 0.4 |
<!-- end -->

<!-- table:selective-cost -->
| Condition | Cost per 1,000 | of which missed fraud | of which reviews | Paired difference | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| reviews and reports | $365 ± 15 | $322 | $43 | reference | – |
| reviews only, unknown = honest, 0% random | $785 ± 37 | $763 | $22 | +$420 ± 32 | under 0.001 |
| reviews only, unknown = honest, 10% random | $784 ± 42 | $742 | $43 | +$419 ± 38 | under 0.001 |
| reviews only, unknown = honest, 30% random | $790 ± 35 | $705 | $85 | +$425 ± 32 | under 0.001 |
| reviews only, reviewed rows, 0% random | $514 ± 21 | $394 | $120 | +$149 ± 25 | under 0.001 |
| reviews only, reviewed rows, 10% random | $692 ± 31 | $610 | $82 | +$326 ± 37 | under 0.001 |
| reviews only, reviewed rows, 30% random | $708 ± 38 | $593 | $115 | +$342 ± 40 | under 0.001 |
| reviews and reports, 10% random | $390 ± 17 | $327 | $63 | +$25 ± 6 | under 0.001 |
<!-- end -->

**Does random exploration pay for itself?** Compared with the same setting without it:

<!-- table:selective-extra -->
| Comparison | Cost per 1,000 | p |
| --- | ---: | ---: |
| reviews only, unknown = honest: 10% random minus none | −$1 ± 21 | 0.95 |
| reviews only, unknown = honest: 30% random minus none | +$5 ± 27 | 0.70 |
| reviews only, reviewed rows: 10% random minus none | +$177 ± 30 | under 0.001 |
| reviews only, reviewed rows: 30% random minus none | +$193 ± 42 | under 0.001 |
<!-- end -->

**What the random reviews found:**

<!-- table:random -->
| Condition | Random reviews in 105 days | Frauds they found |
| --- | ---: | ---: |
| reviews only, unknown = honest, 10% random | 211 | 0.9 |
| reviews only, unknown = honest, 30% random | 631 | 3.0 |
| reviews only, reviewed rows, 10% random | 208 | 0.7 |
| reviews only, reviewed rows, 30% random | 617 | 2.5 |
| reviews and reports, 10% random | 210 | 0.6 |
<!-- end -->

- Exploration never lowered the cost. With 0.7% fraud, a uniform draw is almost always an honest payment.
- Training on reviewed payments only makes the model believe in 5.7 times too much fraud, because reviewed payments are mostly suspicious ones. That was still cheaper than calling everything unknown honest: the exaggeration fills the queue.
- Weighted random reviews repair part of that calibration (0.8 instead of 5.7), and the cost rises. We see two likely reasons and tested neither: a few draws carry weights of several hundred, and a better calibrated model leaves more places empty.

## 4. What the team would have seen

Share of known frauds that were caught, at three moments. The last column is the true share.

<!-- table:seen -->
| Condition | Seen the next morning | Seen 30 days later | True |
| --- | ---: | ---: | ---: |
| Labels 21 days late, some never (the normal case) | 100% ± 0 | 73% ± 2 | 57% ± 2 |
| Every label the next morning | 79% ± 1 | 79% ± 1 | 79% ± 1 |
| Labels 90 days late | 100% ± 0 | 88% ± 1 | 40% ± 2 |
| Late labels, always fill the queue | 100% ± 0 | 82% ± 1 | 71% ± 1 |
| Late labels, never retrained | 100% ± 0 | 49% ± 4 | 34% ± 3 |
| Labels only from reviews | 100% ± 0 | 100% ± 0 | 20% ± 2 |
| Only from reviews, 30% of them random | 100% ± 0 | 100% ± 0 | 24% ± 2 |
| Late labels, logistic regression | 100% ± 0 | 63% ± 2 | 46% ± 2 |
| Late labels, fixed rules | 100% ± 0 | 24% ± 2 | 16% ± 2 |
<!-- end -->

The next morning, nearly the only known frauds are the reviewed ones, so the share is close to 100% whatever the model does.

## 5. Drift

Drift means that gift card fraud starts on day 90, account takeovers become smaller, and card testing fades. In every row calibration and the review line are still updated weekly; only the model is kept.

<!-- table:drift-quality -->
| Condition | PR-AUC | Recall at 1% FPR | Expected ÷ actual | Calibration error | Frauds caught | Value stopped | Reviews a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drift, weekly | 0.70 ± 0.02 | 0.83 ± 0.01 | 0.50 ± 0.02 | 0.52 ± 0.02 | 57% ± 2 | 76% ± 2 | 6.4 ± 0.4 |
| drift, every 4 weeks | 0.63 ± 0.02 | 0.78 ± 0.01 | 0.45 ± 0.02 | 0.58 ± 0.02 | 51% ± 2 | 70% ± 2 | 6.2 ± 0.4 |
| drift, never | 0.43 ± 0.03 | 0.60 ± 0.02 | 0.32 ± 0.03 | 0.70 ± 0.03 | 34% ± 3 | 53% ± 3 | 5.5 ± 0.6 |
| no drift, weekly | 0.77 ± 0.02 | 0.90 ± 0.01 | 0.53 ± 0.03 | 0.48 ± 0.03 | 57% ± 3 | 90% ± 1 | 5.1 ± 0.3 |
| no drift, every 4 weeks | 0.77 ± 0.02 | 0.90 ± 0.01 | 0.54 ± 0.03 | 0.48 ± 0.03 | 58% ± 3 | 89% ± 1 | 5.2 ± 0.3 |
| no drift, never | 0.73 ± 0.02 | 0.87 ± 0.02 | 0.56 ± 0.04 | 0.47 ± 0.04 | 59% ± 4 | 87% ± 2 | 5.8 ± 0.5 |
<!-- end -->

<!-- table:drift-cost -->
| Condition | Cost per 1,000 | of which missed fraud | of which reviews | Paired difference | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| drift, weekly | $365 ± 15 | $322 | $43 | reference | – |
| drift, every 4 weeks | $444 ± 23 | $401 | $43 | +$79 ± 16 | under 0.001 |
| drift, never | $666 ± 38 | $623 | $43 | +$301 ± 40 | under 0.001 |
| no drift, weekly | $184 ± 10 | $150 | $34 | −$181 ± 17 | under 0.001 |
| no drift, every 4 weeks | $196 ± 12 | $162 | $34 | −$170 ± 19 | under 0.001 |
| no drift, never | $214 ± 17 | $174 | $40 | −$151 ± 18 | under 0.001 |
<!-- end -->

<!-- table:drift-extra -->
| Comparison | Cost per 1,000 | p |
| --- | ---: | ---: |
| drift: never minus weekly | +$301 ± 40 | under 0.001 |
| no drift: never minus weekly | +$30 ± 17 | 0.001 |
<!-- end -->

**After the change only.** Day 104 is the first training that can include a full week of the new fraud.

<!-- table:late -->
| Condition | Cost per 1,000, days 104 to 149 | PR-AUC, days 104 to 149 |
| --- | ---: | ---: |
| drift, weekly | $424 ± 27 | 0.74 ± 0.02 |
| drift, every 4 weeks | $582 ± 41 | 0.63 ± 0.02 |
| drift, never | $1,050 ± 70 | 0.28 ± 0.02 |
| no drift, weekly | $168 ± 19 | 0.80 ± 0.02 |
| no drift, every 4 weeks | $174 ± 21 | 0.80 ± 0.02 |
| no drift, never | $193 ± 18 | 0.76 ± 0.02 |
<!-- end -->

- Never retraining costs $301 ± 40 more with drift and $30 ± 17 more without it. Most of the value of retraining here comes from the change in fraud.
- Compare only rows with the same kind of world. The world with drift also contains more fraud after day 90, so its costs are higher for that reason too.

## 6. Capacity

<!-- table:capacity -->
| Places a day | Places used | Cost, model taught by this queue | Cost, model taught by a queue of 20 | Value stopped |
| --- | ---: | ---: | ---: | ---: |
| 5 | 3.2 ± 0.1 | $673 ± 33 | $673 ± 32 | 51% ± 1 |
| 10 | 5.5 ± 0.2 | $461 ± 21 | $462 ± 20 | 69% ± 1 |
| 20 | 6.4 ± 0.4 | $365 ± 15 | $365 ± 15 | 76% ± 2 |
| 30 | 6.4 ± 0.4 | $361 ± 16 | $362 ± 15 | 77% ± 2 |
| 45 | 6.4 ± 0.4 | $361 ± 16 | $362 ± 15 | 77% ± 2 |
| 60 | 6.4 ± 0.4 | $361 ± 16 | $362 ± 15 | 77% ± 2 |
<!-- end -->

The third column is what the capacity really leads to: the model learns from the reviews of that queue. The fourth is what the slider in the app shows: the model taught by 20 reviews a day, with other people using it.

- The shortcut in the app is close: at every capacity the two costs differ by about $1.
- Beyond 20 places almost nothing changes. The model, taught by late labels, sees nothing else worth checking. More reviewers do not help a model that doubts itself.
- With 5 places only 3.2 are used. The line comes from last week, and a quiet day leaves places empty.
