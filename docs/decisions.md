# Design decisions

Sections 1 to 10 were written before any code or result existed. Later changes are listed at the end, with the reason.

## 1. The question

A fraud model learns from labels. Two things are wrong with them:

- **They are late.** A stolen payment is known when the cardholder reports it, often weeks later.
- **They are chosen.** A review gives an answer the same day, but the model picks which payments are reviewed.

So the model learns from a delayed and biased view, and is also judged on it. How much does that cost, in missed fraud and in money?

## 2. Data

A seeded generator writes about 1,000 card payments a day for 150 days, with roughly 0.7% fraud. No real data is used, and no public dataset: the well-known ones need an account, and none records *when* each label arrived.

Honest customers also do odd things: they travel, change phones, buy something expensive and shop in bursts. Without that, the problem would be trivial.

Four fraud patterns, which change over time:

| Pattern | What happens | When |
|---|---|---|
| Card testing | Many tiny payments from one shared device, then a big one | Common early, fades from day 80 |
| Cloned card | In-person payments abroad within a few hours | Steady |
| Account takeover | New device, expensive goods | Steady, but amounts shrink from day 90 |
| Gift cards | Mid-sized gift card payments from the customer's own device | Starts on day 90, soon the largest |

The detector never sees the pattern names, the schedule or the generator's settings. It gets the payments, and labels when they arrive. The rules baseline was written from general knowledge of the first three patterns, as a fraud team would have done before day 90.

**Results on data we generated do not transfer to real fraud.** They show how the mechanism works, not how large it is anywhere.

## 3. When a label becomes known

| Payment | Label |
|---|---|
| Reviewed | The true answer, known the next morning. Reviewers are assumed to be always right |
| Fraud, not reviewed | Reported after a random delay (mean 21 days), or never. Small amounts are reported less often |
| Honest, not reviewed | Never confirmed |

A payment without a label counts as honest in training. That is common practice, and it is wrong for fraud that has not been reported yet. Two alternatives are measured: ignoring recent payments, and training on reviewed payments only.

## 4. The replay

Each morning, and then for each payment in time order:

1. Every seventh morning: train on labels known by now, using days T-67 to T-8.
2. Calibrate on days T-7 to T-1, which training did not see (Platt scaling, two numbers), again with the labels known by now.
3. Choose the review threshold on those same seven days.
4. Score each payment with features from earlier payments only, then decide at once whether to review it.

Days 0 to 44 are a warm-up, where the fixed rules choose the reviews. Days 45 to 149 are measured.

## 5. Which payments are reviewed

Priority is `probability of fraud x money at stake`. The threshold is the priority that would have used the daily capacity over the last seven days, and never below the cost of a review. Decisions are made one by one, so a bad threshold fills the queue by noon or leaves it half empty. Sorting the whole day and taking the top 20 would use the future.

**Random exploration** gives a share of the capacity to payments drawn at random, whatever their score.

## 6. Models

Rules, logistic regression and gradient boosting (scikit-learn), each in its own replay with its own labels, because its choices decide what it learns. One fixed setting each, no tuning. All three get the same calibration and the same threshold rule.

No feature uses earlier fraud labels (such as "fraud rate at this shop"). It would help, but features would then depend on the review policy, which makes comparisons harder to read.

## 7. What is measured

On days 45 to 149, using the score each payment got at the time, against the true labels that only the generator knows:

- PR-AUC, and recall at a 1% false positive rate
- calibration: fraud expected divided by actual fraud, and expected calibration error
- cost per 1,000 payments, under **assumed** prices: a missed fraud costs its amount plus $15, a review costs $5, and checking an honest customer costs another $5 in annoyance. A review of a fraud stops the whole loss.

Two reference points: reviewing nothing, and a perfect reviewer with the same capacity.

20 seeds. Each seed is a new world. Differences are paired by seed, with a 95% t-interval and a paired t-test.

## 8. Experiments, fixed in advance

| Experiment | Conditions |
|---|---|
| Models | rules, logistic regression, boosting |
| Label delay | mean 0, 7, 21, 45 and 90 days; and "ignore the most recent 21 days"; reference: every label the next morning |
| Selective labels | no customer reports at all, so labels come only from reviews: with unknown = honest or reviewed rows only, and 0%, 10% or 30% random exploration |
| Drift | with and without drift, retraining weekly, every four weeks or never |
| Capacity | 5 to 60 reviews a day |

The main comparison in each is boosting at the default settings (21 days, 20 reviews, weekly) unless stated.

## 9. Stack

Python, NumPy and scikit-learn. Standard-library server; plain HTML, CSS and JavaScript page. The browser only draws.

## 10. Out of scope

Blocking a card after a caught fraud (later payments of the same thief are counted separately), reviewer mistakes, real payments or declines, graph models, deep learning, tuning.

## Changes after results were seen

- **2026-12-24, after a trial on four seeds, before any benchmark:** four seeds (1, and 901 to 903) were run once to see whether the code worked. Two things changed.
  - The review line in section 5 was "never below the cost of a review". That ignored the $5 for annoying an honest customer. The line is now the exact break-even: `chance x (amount + 15 + 5) >= 5 + 5`.
  - Late labels made the model doubt real fraud so much that it left more than half of the review places empty. One condition was added to test the obvious remedy: always fill the queue.
  - The trial already showed random exploration not helping. The planned conditions were kept as they were.
- **2026-12-24, found by a test, before any benchmark:** random reviews first had a daily limit of their own. On busy draws the limit cut some off, so the real chance was about 20% lower than the chance used as a training weight. The limit was removed; only the total capacity limits them now.
- **2026-12-24, after the benchmark:** no model setting, price or condition was changed after the results. Two results went against what we expected, and both are kept: random exploration did not pay for itself, and always filling the queue cost more.
- **2026-12-24, the page:**
  - The capacity slider keeps the model that a queue of 20 taught. Real feedback would need a new replay for every slider position. The capacity experiment checks this shortcut: costs differ by about $1 per 1,000 payments.
  - Day 113 was picked as a clear example, and the page says so. Seed 1 was fixed before the page existed.
  - Every quiet dot in the first version was a fraud, because only important payments were drawn. That gave the answer away, so a random 5% of ordinary payments is drawn too.
- **2026-12-24, planted bugs:** the first run missed 1 of 19: training on reviewed rows also took frauds that customers had reported. No test had both reports and that setting. A test was added. The benchmark was not affected, because it uses that setting only without reports.
- **2026-12-24, one thread:** in a clean clone on a busy machine the first replay took 72 seconds, because the tree library started ten threads. It now uses one: 19 seconds under a similar load. The answers for three scenarios were compared byte by byte with the recording and are identical.
