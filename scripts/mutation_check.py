"""Plant one bug at a time in a copy of the code. The tests must notice each one.

  python -m scripts.mutation_check

A clean copy runs first, because a broken harness would look like a catch.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ["tests/test_features.py", "tests/test_review.py", "tests/test_measure.py", "tests/test_replay.py"]
BUGS = [  # what goes wrong, file, right text, wrong text
    ("a payment sees itself in its features", "features.py", "        table[row] = memory.describe(*payment)\n        memory.remember(*payment)", "        memory.remember(*payment)\n        table[row] = memory.describe(*payment)"),
    ("the 24-hour window never forgets", "features.py", "mine.recent[0][0] <= time - DAY", "mine.recent[0][0] <= time - 99 * DAY"),
    ("a shared device counts its own card", "features.py", "sum(other != card and t", "sum(t"),
    ("training sees labels before they arrive", "replay.py", "known = self.past.known_from[rows] <= today", "known = self.past.known_from[rows] <= 10 * today"),
    ("a report is known the day it is made, a day early", "replay.py", "world.delay_draw).astype(int) + 1", "world.delay_draw).astype(int)"),
    ("training overlaps the calibration week", "replay.py", "last = newest - CHECK_DAYS", "last = newest"),
    ("the threshold is chosen on the coming week", "replay.py", "self.believe(self.days(today - CHECK_DAYS, today))[1]", "self.believe(self.days(today, today + CHECK_DAYS))[1]"),
    ("training on reviewed rows takes every known fraud", "replay.py", "looked_at = known & (self.past.reviewed[rows] | self.setup.all_labels)", "looked_at = known"),
    ("random reviews are not weighted", "replay.py", "weights[lucky] = 1 / self.past.draw_chance[rows][lucky]", "weights[lucky] = 1"),
    ("honest payments are reported as fraud", "replay.py", "np.where(world.fraud & (world.report_draw < likely)", "np.where((world.report_draw < likely)"),
    ("small frauds are reported as often as large ones", "replay.py", "setup.reported * world.amount / (world.amount + 10)", "setup.reported * world.amount / world.amount"),
    ("what-if ignores the capacity", "replay.py", "line = replay.choose_line(replay.weeks[today], capacity)", "line = replay.choose_line(replay.weeks[today], replay.setup.capacity + 1)"),
    ("the desk never fills up", "review.py", "np.cumsum(above) <= self.places_by_score", "np.cumsum(above) <= 10**6"),
    ("places are not used up between payments", "review.py", "self.places_by_score -= int(chosen.sum())", "pass"),
    ("the threshold is one day's worth, not a week's", "review.py", "round(per_day * past_days)", "round(per_day)"),
    ("break-even forgets the annoyed customer", "review.py", "return prices.review + prices.annoyed_customer", "return prices.review"),
    ("missed fraud counts reviewed fraud", "measure.py", "[fraud & ~looked].sum()", "[fraud].sum()"),
    ("recall is read at a 10% false positive rate", "measure.py", "FALSE_POSITIVE_RATE = 0.01", "FALSE_POSITIVE_RATE = 0.10"),
    ("a reversed score is accepted by the calibration", "models.py", "if slope > 0 else cls()", "if True else cls()"),
]


def tests_pass(bug: tuple | None) -> bool:
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for part in ("fraud", "tests"):
            shutil.copytree(ROOT / part, copy / part)
        shutil.copy(ROOT / "pyproject.toml", copy)
        if bug:
            _, name, right, wrong = bug
            file = copy / "fraud" / name
            code = file.read_text()
            assert code.count(right) == 1, f"'{right}' must appear once in {name}"
            file.write_text(code.replace(right, wrong))
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", *TESTS], cwd=copy,
                              capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2"})
        if done.returncode not in (0, 1):
            raise SystemExit(f"The tests did not run:\n{done.stdout}{done.stderr}")
        return done.returncode == 0


def main() -> None:
    if not tests_pass(None):
        raise SystemExit("The tests fail on the clean copy, so this check proves nothing.")
    print("clean copy: tests pass")
    caught = {}
    for bug in BUGS:
        caught[bug[0]] = not tests_pass(bug)
        print(f"{'caught' if caught[bug[0]] else 'MISSED'}: {bug[0]}", flush=True)
    path = ROOT / "results" / "mutations.json"
    path.write_text(json.dumps({"clean_copy_passes": True, "caught": caught}, indent=1) + "\n")
    if not all(caught.values()):
        raise SystemExit("Some planted bugs were missed.")


if __name__ == "__main__":
    main()
