# Fraud Engine

A fraud model learns from labels that arrive weeks late and only for some payments. This replays 150 days of simulated card payments and measures what that costs.

[![tests](https://github.com/sankrantisrikar/fraud-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/sankrantisrikar/fraud-engine/actions/workflows/ci.yml)

![The guided demo: a day that looks perfect the next morning, the frauds reported later, the ones never reported, a model that doubts real fraud, the capacity slider, a fix that costs more, and a model that only learns from its own reviews](docs/media/demo.gif)

This is a real recording of the app running locally, with the replays computed just before it ([video](docs/media/demo.mp4)). You can also [click through a recorded run](https://sankrantisrikar.github.io/fraud-engine/demo/). That page shows saved results; nothing is computed behind it, but every slider works.

```bash
git clone https://github.com/sankrantisrikar/fraud-engine.git
cd fraud-engine
make demo
```

Needs Python 3.13 (tested on macOS and in a 2-core Linux container). No API key and no account. All payments, frauds and prices are invented.

## The problem

A bank can check only a few payments a day, so a model picks them. When it picks a fraud, the answer is known the next morning. When it misses one, the answer comes weeks later, when the customer notices, or never.

Until then the missed fraud counts as an honest payment, in training and in the reports. So the model is taught to doubt real fraud, and the team sees a detection rate that is far too good.

## How it works

```mermaid
flowchart LR
    a["Payment"] --> b["Features from<br>earlier payments only"] --> c["Model and<br>calibration"]
    c --> d["Chance x money at stake<br>above the review line?"]
    d -- yes --> e["Reviewed: answer<br>the next morning"]
    d -- no --> f["Not reviewed: answer<br>weeks later, or never"]
    e --> g["Labels known today"]
    f --> g
    g -- every 7 days --> c
```

- **The one rule:** nothing may be used before it was known. Every payment is scored with features from earlier payments and a model trained on labels that had arrived by that morning ([`fraud/replay.py`](fraud/replay.py)).
- **The review line** is chosen on the past seven days for a given capacity, and never below the point where a review pays for itself ([`fraud/review.py`](fraud/review.py)). Payments are decided one by one, not sorted at the end of the day.
- **The generator** has four fraud patterns that change over time ([`fraud/world.py`](fraud/world.py)). The models never see its rules.

![Day 113 as it looked the next morning: seven frauds known, seven caught](docs/media/app.png)

## Results

Gradient boosting unless stated, 20 reviews a day, days 45 to 149. Mean of 20 simulated worlds, about 106,000 payments and 750 frauds in each; ± is a 95% interval over worlds. **Costs use assumed prices:** a missed fraud costs its amount plus $15, a review $5, and an honest customer who is checked another $5.

<!-- table:main -->
| What the model learned from | Cost per 1,000 payments | Fraud value stopped | PR-AUC | Recall at 1% FPR | Expected ÷ actual fraud |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Labels 21 days late, some never** (the normal case) | $365 ± 15 | 76% ± 2 | 0.70 ± 0.02 | 0.83 ± 0.01 | 0.50 ± 0.02 |
| Every label the next morning | $272 ± 15 | 86% ± 1 | 0.81 ± 0.01 | 0.90 ± 0.01 | 0.93 ± 0.01 |
| Labels 90 days late | $529 ± 37 | 63% ± 3 | 0.58 ± 0.02 | 0.73 ± 0.02 | 0.34 ± 0.02 |
| Late labels, always fill the queue | $446 ± 16 | 77% ± 1 | 0.75 ± 0.01 | 0.86 ± 0.01 | 0.65 ± 0.01 |
| Late labels, never retrained | $666 ± 38 | 53% ± 3 | 0.43 ± 0.03 | 0.60 ± 0.02 | 0.32 ± 0.03 |
| Labels only from reviews | $785 ± 37 | 42% ± 4 | 0.32 ± 0.03 | 0.46 ± 0.03 | 0.18 ± 0.02 |
| Only from reviews, 30% of them random | $790 ± 35 | 47% ± 4 | 0.36 ± 0.03 | 0.49 ± 0.02 | 0.21 ± 0.02 |
| Late labels, logistic regression | $499 ± 17 | 67% ± 2 | 0.49 ± 0.02 | 0.67 ± 0.02 | 0.41 ± 0.02 |
| Late labels, fixed rules | $1,024 ± 37 | 23% ± 1 | 0.21 ± 0.02 | 0.30 ± 0.01 | 0.32 ± 0.02 |
| Perfect reviewer, same capacity | $38 ± 2 | – | – | – | – |
| Review nothing | $1,291 ± 55 | 0% | – | – | – |
<!-- end -->

- **Late and missing labels raise the cost by about a third.** Paired by world, the difference to prompt labels is $93 ± 19 per 1,000 payments.
- **The model learns to doubt real fraud.** It expects half of the frauds that really happen. So it uses only 6 of its 20 review places.
- **The obvious fix costs more.** Forcing people to use all places catches more frauds (71% instead of 57%) but not more money, and honest customers pay for it: $81 ± 22 more.
- **Random reviews did not help.** Drawing 30% of the reviews at random found about 3 frauds in 105 days. They changed nothing in one setting and added about $190 in the other. With fraud this rare, uniform draws are nearly always honest payments.
- **The reports look perfect when things are worst.** With labels only from reviews, the team sees 100% of known frauds caught. The truth is 21%.

Methods, all tables and raw files: [docs/benchmarks.md](docs/benchmarks.md).

## What was tested

63 automated tests, including these attempts to break it:

| Attempt | Result |
|---|---|
| Replace every payment and answer after day 70 | Every score, line and decision before day 70 is identical |
| Change labels that had not arrived yet | Nothing changes before they arrive. Afterwards it does |
| Score one payment at a time, not a day at a time | Same scores and same decisions |
| Compare features with a slow version written from the definition | Equal for 600 random payments and every fraud |
| Shuffle the answers | PR-AUC falls to the base rate, so no feature leaks the answer |
| Check the weights of random reviews | **Failed at first:** a daily limit made the real chance 20% lower than the weight said. Fixed before any benchmark |
| Plant 19 bugs one at a time ([script](scripts/mutation_check.py)) | All 19 caught. The first attempt missed one, so a test was added |

## Design trade-offs

| Choice | Gains | Costs |
|---|---|---|
| Synthetic payments | The truth is known, even for frauds nobody reports | Numbers say nothing about real fraud |
| Unknown counts as honest | Common practice, so the harm is worth measuring | The model doubts real fraud |
| One week kept out for calibration and the review line | Neither is chosen on training data | New fraud reaches training a week later |
| Each model lives with its own labels | Shows the real feedback | A model is judged together with its choices |
| No tuning | Compares situations, not effort | No model is at its best |

## Limitations

- **We wrote both the fraud and the test.** Results on generated data do not transfer to real fraud. They show how the mechanism works, not how large it is.
- Fraud is about 0.7% of payments here. In many real portfolios it is far rarer, which makes learning harder.
- Reviewers are never wrong, and catching one fraud does not block the card, so later payments of the same thief still count.
- Prices are assumed. The capacity slider changes who is reviewed, not what the model has learned.
- Uniform random review was the only exploration tested. Drawing more often near the review line may do better.
- Correcting labels for the known reporting delay is a standard remedy and was not tried.

## Commands

| Command | What it runs |
|---|---|
| `make demo` | The app, on a free local port |
| `make test` | All tests. Browser tests are skipped if no browser is installed |
| `make lint` | Style, and that every table matches its result file |
| `make bench` | Every experiment, about 21 minutes, then refreshes the tables |
| `make mutants` | Plants 19 bugs and checks that the tests notice |
| `make record` | Re-creates the screenshot, video and replay |

`fraud/` is the library, server and page. `bench/` writes `results/`. Design history is in [docs/decisions.md](docs/decisions.md), interview notes in [docs/interview.md](docs/interview.md).

## Credits and license

Built by Srikar Sankranti with substantial help from Claude, Anthropic's AI model, which wrote much of the code, tests and documentation under my direction.

No real or third-party data is included. The code is under the [MIT License](LICENSE).
