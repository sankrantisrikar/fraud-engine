# Interview notes

## The project in 30 seconds

Fraud labels arrive late, and only for payments somebody checked or a customer reported. I replay simulated payments in time order, let the model live with the labels its own choices produce, and measure the cost. Late labels made the model expect half of the real fraud, and raised the cost by about a third. The obvious fixes, random reviews and always filling the queue, did not pay off here.

## Critical code, in reading order

1. `Memory.describe` and `Memory.remember` in `fraud/features.py`. A payment is described first and remembered afterwards, so it never sees itself.
2. `Replay.start_day` and `weekly_update` in `fraud/replay.py`. The morning: what is known, train, calibrate, choose the line.
3. `Replay.known_rows`. The heart of the project: a fraud that is not known yet is labelled honest.
4. `priority`, `break_even` and `threshold` in `fraud/review.py`. When a review pays for itself.
5. `Desk.decide`. Payments are decided in order and cannot be called back.
6. `what_if`. The slider: other decisions, same model.
7. `as_seen` in `fraud/measure.py`. Why the dashboard shows 100%.

## Likely questions

**Why does delay hurt calibration more than ranking?** Unreported frauds carry the label "honest". That lowers the predicted chance for payments like them, but they still tend to rank above ordinary payments.

**Why does calibration matter if you only take the top 20?** Because the line is not only a rank. A review must be expected to save more than it costs, so a model that halves every probability leaves places empty.

**Derive the break-even point.** Review if `p x (amount + 15) > 5 + (1 - p) x 5`. Move the last term over: `p x (amount + 15 + 5) > 10`.

**Why PR-AUC and not ROC-AUC?** With 0.7% fraud, the false positive rate looks small even when most alarms are wrong. Precision shows it.

**Why did exploration fail?** Six random reviews a day at 0.7% fraud find one fraud a month. Weighted by hundreds, such draws add noise. Drawing by risk level would be the next thing to try.

**How do you know nothing leaks?** I replace all payments and labels after a day and check that every earlier decision is identical. I also shuffle the labels and see PR-AUC fall to the base rate.

**What would you do about the delay at work?** Estimate how much fraud is usually reported after a given age, and correct young labels for it. Report detection rates by the age of the payments, never for last week alone. I have not built the first one here.

**What went wrong during the build?** Random reviews had a daily limit. On days with many draws it cut some off, so the real chance was 20% below the weight I trained with. A test that adds up the weights found it.

## Answer these without help

1. A dashboard says 98% of last week's fraud was caught. What do you ask before believing it, and what number would you show?
2. Halve every probability but keep the order. Which of PR-AUC, recall at 1% FPR, cost and queue length change, and why?
3. The replay trains on days T-67 to T-8 and calibrates on T-7 to T-1. What goes wrong if you calibrate on the training days, and what if you wait 30 days for complete labels?

## Resume bullets

- Built a time-ordered fraud replay with delayed and selective labels, cost-based review decisions and weekly retraining; over 20 simulated worlds, late labels halved the model's expected fraud and raised assumed cost by 34% (paired difference $93 ± 19 per 1,000 payments).
- Showed by simulation that two common remedies, random exploration and always filling the review queue, did not lower cost at 0.7% fraud, and guarded the replay against leakage with future-replacement, one-by-one and label-shuffle tests plus MUTANTS planted bugs.
