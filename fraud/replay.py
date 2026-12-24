"""Live through the payments day by day, knowing only what was known at the time."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import MODELS, Platt, Rules
from .review import Desk, break_even, open_desk, priority, threshold
from .world import DAY, World

WARM_UP = 45  # days run by the fixed rules
TRAIN_DAYS = 60
CHECK_DAYS = 7  # for calibration and the threshold, not used in training
NEVER = 10**6


@dataclass(frozen=True)
class Setup:
    model: str = "boosting"
    capacity: int = 20  # reviews a day
    explore: float = 0.0  # share of the capacity given to payments drawn at random
    delay: float = 21.0  # mean days until a missed fraud is reported
    reported: float = 0.9  # share of large missed frauds ever reported; small ones less often
    unknown_is_honest: bool = True  # if False, learn from reviewed payments only
    ignore_recent: int = 0  # leave this many recent days out of training and calibration
    retrain_every: int | None = 7  # None: only once, after the warm-up
    fill_queue: bool = False  # review up to the capacity even if the model says it is not worth it
    all_labels: bool = False  # reference: every true label arrives the next morning


@dataclass
class History:
    """One value per payment. What was believed and done at the time, and when the truth became known."""
    chance: np.ndarray
    priority: np.ndarray
    line: np.ndarray
    chosen: np.ndarray
    lucky: np.ndarray
    known_from: np.ndarray  # first morning on which the label is known
    draw_chance: np.ndarray  # chance of a random review

    @property
    def reviewed(self) -> np.ndarray:
        return self.chosen | self.lucky


class Replay:
    def __init__(self, world: World, features: np.ndarray, setup: Setup):
        self.world, self.features, self.setup = world, features, setup
        n = len(world.time)
        self.day_of = world.day
        self.starts = np.searchsorted(self.day_of, np.arange(self.day_of[-1] + 2))
        self.report_day = report_day(world, setup)
        self.past = History(np.zeros(n), np.zeros(n), np.full(n, np.inf), np.zeros(n, bool), np.zeros(n, bool),
                            np.where(setup.all_labels, self.day_of + 1, self.report_day), np.zeros(n))
        self.detector, self.calibrator = Rules(), Platt()
        self.line, self.desk, self.trained_on = np.inf, None, None
        self.weeks = {}  # first day -> what the threshold of that week was chosen from

    def days(self, first: int, last: int) -> slice:
        """Rows of the days first to last - 1."""
        first, last = np.clip([first, last], 0, len(self.starts) - 1)
        return slice(self.starts[first], self.starts[last])

    def known_rows(self, rows: slice, today: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row numbers, labels as known this morning, and weights."""
        numbers = np.arange(rows.start, rows.stop)
        known = self.past.known_from[rows] <= today
        labels = known & self.world.fraud[rows]
        weights = np.ones(len(numbers))
        if not self.setup.unknown_is_honest:
            looked_at = known & (self.past.reviewed[rows] | self.setup.all_labels)
            lucky = self.past.lucky[rows]
            weights[lucky] = 1 / self.past.draw_chance[rows][lucky]  # one drawn payment stands for many
            return numbers[looked_at], labels[looked_at], weights[looked_at]
        return numbers, labels, weights

    def start_day(self, today: int) -> None:
        if today >= CHECK_DAYS and (today % 7 == WARM_UP % 7 or not self.weeks):
            self.weekly_update(today)
        self.desk = self.open_desk(today, self.line, self.setup.capacity)

    def open_desk(self, today: int, line: float, capacity: int) -> Desk:
        """No reviews in the first week, when there is no past to choose a threshold from."""
        week = self.days(today - CHECK_DAYS, today)
        return open_desk(line, capacity if today >= CHECK_DAYS else 0, self.setup.explore,
                         (week.stop - week.start) / CHECK_DAYS)

    def choose_line(self, week_priorities: np.ndarray, capacity: int) -> float:
        lowest = 0.0 if self.setup.fill_queue else break_even()
        return threshold(week_priorities, CHECK_DAYS, capacity * (1 - self.setup.explore), lowest)

    def weekly_update(self, today: int) -> None:
        newest = today - self.setup.ignore_recent
        if self.should_train(today):
            last = newest - CHECK_DAYS
            rows, labels, weights = self.known_rows(self.days(last - TRAIN_DAYS, last), today)
            if labels.any() and not labels.all():
                self.detector = MODELS[self.setup.model]().fit(self.features[rows], labels, weights)
                self.trained_on = rows
        if today >= WARM_UP:
            rows, labels, weights = self.known_rows(self.days(newest - CHECK_DAYS, newest), today)
            self.calibrator = Platt.fit(self.detector.score(self.features[rows]), labels, weights)
        # The threshold needs no labels, so it always uses the latest week.
        self.weeks[today] = self.believe(self.days(today - CHECK_DAYS, today))[1]
        self.line = self.choose_line(self.weeks[today], self.setup.capacity)

    def should_train(self, today: int) -> bool:
        every = self.setup.retrain_every
        return today == WARM_UP or (today > WARM_UP and every is not None and (today - WARM_UP) % every == 0)

    def believe(self, rows: slice) -> tuple[np.ndarray, np.ndarray]:
        chance = self.calibrator.chance(self.detector.score(self.features[rows]))
        return chance, priority(chance, self.world.amount[rows])

    def take(self, rows: slice) -> None:
        """Score and decide on payments of today, in order. Any number at a time gives the same answer."""
        past, today = self.past, self.day_of[rows.start]
        past.chance[rows], past.priority[rows] = self.believe(rows)
        past.line[rows] = self.desk.line
        past.draw_chance[rows] = self.desk.random_chance
        past.chosen[rows], past.lucky[rows] = self.desk.decide(past.priority[rows], self.world.explore_draw[rows])
        past.known_from[rows] = np.where(past.reviewed[rows], today + 1, past.known_from[rows])

    def run(self, at_once: int | None = None) -> History:
        for today in range(len(self.starts) - 1):
            self.start_day(today)
            rows = self.days(today, today + 1)
            step = at_once or max(1, rows.stop - rows.start)
            for start in range(rows.start, rows.stop, step):
                self.take(slice(start, min(start + step, rows.stop)))
        return self.past


def what_if(replay: Replay, capacity: int) -> tuple[np.ndarray, np.ndarray]:
    """The reviews and thresholds this model would have led to with another capacity.

    The model stays the same, although other reviews would have taught it other things.
    """
    past, line = replay.past, np.inf
    reviewed, lines = np.zeros(len(past.chance), bool), np.full(len(past.chance), np.inf)
    for today in range(len(replay.starts) - 1):
        if today in replay.weeks:
            line = replay.choose_line(replay.weeks[today], capacity)
        rows = replay.days(today, today + 1)
        chosen, lucky = replay.open_desk(today, line, capacity).decide(past.priority[rows],
                                                                       replay.world.explore_draw[rows])
        reviewed[rows], lines[rows] = chosen | lucky, line
    return reviewed, lines


def report_day(world: World, setup: Setup) -> np.ndarray:
    """The morning on which a fraud nobody reviewed becomes known, or NEVER. Honest payments are never confirmed."""
    likely = setup.reported * world.amount / (world.amount + 10)
    arrives = (world.time / DAY + setup.delay * world.delay_draw).astype(int) + 1
    return np.where(world.fraud & (world.report_draw < likely), arrives, NEVER)
