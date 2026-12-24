# Benchmarks

`make bench` reruns everything here. Tables are generated from `results/*.json` by `python -m bench.report`, and CI fails if they differ.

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
<!-- end -->

Apple M4, 10 cores, 16 GB, Python 3.13.5, NumPy 2.5.5, scikit-learn 1.10.0, three workers with one thread each. Other projects were running on the same machine, as the load averages show. That affects the times and nothing else, because every result is seeded.

## 1. Models

Each model runs its own replay and learns from its own reviews.

<!-- table:models-quality -->
<!-- end -->

<!-- table:models-cost -->
<!-- end -->

The rules were written for the fraud of the first 90 days and never learn. They are a simple baseline and not a tuned rule set.

**The same decisions with other prices.** Decisions were made with the assumed prices; only the bill changes.

<!-- table:prices -->
<!-- end -->

## 2. Label delay

The delay is the mean time until a customer reports a missed fraud. Reported means up to 90% for large amounts and less for small ones, so even with no delay some labels never come. The last row gives every true label the next morning.

<!-- table:delay-quality -->
<!-- end -->

<!-- table:delay-cost -->
<!-- end -->

- Ranking suffers (PR-AUC 0.76 to 0.58), and calibration suffers more (0.82 to 0.34).
- **Ignoring the most recent 21 days did not help.** The labels are more complete, but the model learns about new fraud three weeks later.
- **Filling the queue** gives the model more labels and a better PR-AUC, yet costs more: it stops about the same money and checks many more honest customers.
- Knowing every label the next morning is not cheaper than a delay of 0 days, although ranking and calibration are better. We did not look into why.

## 3. Selective labels

No customer reports anything, so a label exists only where somebody looked.

<!-- table:selective-quality -->
<!-- end -->

<!-- table:selective-cost -->
<!-- end -->

**Does random exploration pay for itself?** Compared with the same setting without it:

<!-- table:selective-extra -->
<!-- end -->

**What the random reviews found:**

<!-- table:random -->
<!-- end -->

- Exploration never lowered the cost. With 0.7% fraud, a uniform draw is almost always an honest payment.
- Training on reviewed payments only makes the model believe in 5.7 times too much fraud, because reviewed payments are mostly suspicious ones. That was still cheaper than calling everything unknown honest: the exaggeration fills the queue.
- Weighted random reviews repair part of that calibration (0.8 instead of 5.7), and the cost rises. We see two likely reasons and tested neither: a few draws carry weights of several hundred, and a better calibrated model leaves more places empty.

## 4. What the team would have seen

Share of known frauds that were caught, at three moments. The last column is the true share.

<!-- table:seen -->
<!-- end -->

The next morning, nearly the only known frauds are the reviewed ones, so the share is close to 100% whatever the model does.

## 5. Drift

Drift means that gift card fraud starts on day 90, account takeovers become smaller, and card testing fades. In every row calibration and the review line are still updated weekly; only the model is kept.

<!-- table:drift-quality -->
<!-- end -->

<!-- table:drift-cost -->
<!-- end -->

<!-- table:drift-extra -->
<!-- end -->

**After the change only.** Day 104 is the first training that can include a full week of the new fraud.

<!-- table:late -->
<!-- end -->

- Never retraining costs $301 ± 40 more with drift and $30 ± 17 more without it. Most of the value of retraining here comes from the change in fraud.
- Compare only rows with the same kind of world. The world with drift also contains more fraud after day 90, so its costs are higher for that reason too.

## 6. Capacity

<!-- table:capacity -->
<!-- end -->

The third column is what the capacity really leads to: the model learns from the reviews of that queue. The fourth is what the slider in the app shows: the model taught by 20 reviews a day, with other people using it.

CAPACITY_NOTES
