"""The replay may not know anything early. Most tests change the future and expect the past to stay the same."""
import numpy as np
import pytest

from fraud.features import stream
from fraud.measure import as_seen, summary
from fraud.replay import CHECK_DAYS, WARM_UP, Replay, Setup, what_if
from fraud.world import DAY

BELIEFS = ("chance", "priority", "line", "chosen", "lucky")
SETUPS = {
    "boosting": Setup(capacity=12),
    "logistic": Setup(model="logistic", capacity=12),
    "rules": Setup(model="rules", capacity=12),
    "random": Setup(model="logistic", capacity=12, explore=0.3, reported=0, unknown_is_honest=False),
}


@pytest.fixture(scope="module")
def runs(world, features):
    replays = {name: Replay(world, features, setup) for name, setup in SETUPS.items()}
    for replay in replays.values():
        replay.run()
    return replays


def same_until(a, b, row):
    return all(np.array_equal(getattr(a, name)[:row], getattr(b, name)[:row]) for name in BELIEFS)


@pytest.mark.parametrize("name", SETUPS)
def test_one_payment_at_a_time_equals_a_day_at_a_time(world, features, runs, name):
    again = Replay(world, features, SETUPS[name]).run(at_once=1 if name != "boosting" else 7)
    past = runs[name].past
    for field in ("chance", "priority", "line"):
        assert getattr(again, field) == pytest.approx(getattr(past, field), rel=1e-9)
    for field in ("chosen", "lucky", "known_from"):
        assert np.array_equal(getattr(again, field), getattr(past, field))


@pytest.mark.parametrize("name", ["boosting", "random"])
def test_a_world_that_ends_early_gives_the_same_past(world, features, runs, name):
    """Nothing in the first 70 days may depend on days 70 to 89."""
    cut = np.searchsorted(world.time, 70 * DAY)
    short = Replay(world.rows(slice(cut)), features[:cut], SETUPS[name]).run()
    assert same_until(short, runs[name].past, cut)


def test_changing_payments_and_answers_of_the_future(world, runs):
    cut = np.searchsorted(world.time, 70 * DAY)
    changed = world.rows(slice(None))
    changed.pattern[cut:] = 1 - (changed.pattern[cut:] > 0)
    changed.amount[cut:] = 5_000.0
    changed.device[cut:] = 12345
    again = Replay(changed, stream(changed), SETUPS["boosting"]).run()
    past = runs["boosting"].past
    assert same_until(again, past, cut)
    assert not np.array_equal(again.chance[cut:], past.chance[cut:])


def test_a_label_changes_nothing_before_it_arrives(world, features, runs):
    """Turn frauds that were still unknown on day 73 into honest payments. Until then nobody could tell."""
    today = 73
    past = runs["boosting"].past
    still_unknown = world.fraud & (world.day < today) & (past.known_from > today)
    assert still_unknown.sum() > 20
    changed = world.rows(slice(None))
    changed.pattern[still_unknown] = 0
    again = Replay(changed, features, SETUPS["boosting"]).run()
    assert same_until(again, past, np.searchsorted(world.time, today * DAY))
    assert not np.array_equal(again.chance, past.chance)  # later it does matter


def test_training_rows_and_labels(world, features):
    replay = Replay(world, features, SETUPS["boosting"])
    for today in range(66 + 1):
        replay.start_day(today)
        if today < 66:
            replay.take(replay.days(today, today + 1))
    assert today == 66 and (today - WARM_UP) % 7 == 0
    assert world.day[replay.trained_on].max() == today - CHECK_DAYS - 1
    rows, labels, _ = replay.known_rows(replay.days(0, today), today)
    late = world.fraud[rows] & ~labels
    assert late.any()
    assert (replay.past.known_from[rows[labels]] <= today).all()
    assert (replay.past.known_from[rows[late]] > today).all()


def test_reviewed_rows_only_never_uses_an_unreviewed_payment(world, runs):
    replay = runs["random"]
    rows, labels, weights = replay.known_rows(replay.days(20, 80), 80)
    past = replay.past
    assert past.reviewed[rows].all()
    assert np.array_equal(labels, world.fraud[rows])
    assert (weights[past.chosen[rows]] == 1).all()
    # Random reviews stand for all payments: their weights add up to about the number of payments.
    assert weights[past.lucky[rows]].sum() == pytest.approx(((world.day >= 20) & (world.day < 80)).sum(), rel=0.2)


def test_reviewed_rows_only_also_leaves_out_reported_frauds(world, features):
    """With reports there are known frauds that nobody reviewed. This setting must still skip them."""
    replay = Replay(world, features, Setup(model="rules", unknown_is_honest=False))
    past = replay.run()
    rows, _, _ = replay.known_rows(replay.days(0, 80), 80)
    assert (world.fraud & (past.known_from <= 80) & ~past.reviewed)[: replay.starts[80]].sum() > 20
    assert past.reviewed[rows].all()


@pytest.mark.parametrize("name", SETUPS)
def test_never_more_reviews_than_places(world, runs, name):
    past, setup = runs[name].past, SETUPS[name]
    per_day = np.bincount(world.day, past.reviewed)
    assert per_day.max() <= setup.capacity and per_day[:CHECK_DAYS].sum() == 0
    assert per_day[CHECK_DAYS:].sum() > 0


def test_what_if_with_the_real_capacity_is_what_happened(runs):
    for name in ("boosting", "random"):
        replay = runs[name]
        reviewed, lines = what_if(replay, SETUPS[name].capacity)
        assert np.array_equal(reviewed, replay.past.reviewed)
        assert np.array_equal(lines, replay.past.line)
        assert not what_if(replay, 0)[0].any()


def test_shuffled_answers_leave_nothing_to_learn(world, features, rng):
    """If the score still found fraud here, some feature would be leaking the answer."""
    changed = world.rows(slice(None))
    changed.pattern[:] = rng.permutation(changed.pattern)
    result = summary(changed, Replay(changed, features, SETUPS["boosting"]).run())
    base_rate = result["frauds"] / result["payments"]
    assert result["pr_auc"] < 2 * base_rate
    assert result["recall_at_1pct"] < 0.05


def test_calibrated_on_later_days_when_every_label_is_known(world, features):
    """The days judged here were used neither for training nor for calibration."""
    result = summary(world, Replay(world, features, Setup(all_labels=True)).run())
    assert result["expected_over_actual"] == pytest.approx(1, abs=0.25)
    assert result["calibration_error"] < 0.4


def test_late_labels_make_the_model_doubt_real_fraud(world, features):
    now = summary(world, Replay(world, features, Setup(delay=0)).run())
    late = summary(world, Replay(world, features, Setup(delay=60)).run())
    assert late["expected_over_actual"] < 0.75 * now["expected_over_actual"]


def test_missed_fraud_is_invisible_the_next_morning(world, runs):
    past = runs["boosting"].past
    rows = world.day >= WARM_UP
    truth = past.reviewed[rows & world.fraud].mean()
    next_morning, month_later = (as_seen(world, past, rows, days) for days in (1, 30))
    assert next_morning > 0.95 > month_later > truth
