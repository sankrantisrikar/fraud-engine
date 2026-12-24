"""The committed results must come from this code: run one world again and compare."""
import json

import pytest

from bench.common import RESULTS, mean_with_interval, paired
from bench.experiments import run_seed


def test_first_world_again():
    """Tree splits can differ slightly between processors, so a small difference in cost is allowed."""
    again = run_seed("models", 1)
    saved = json.loads((RESULTS / "models.json").read_text())["conditions"]
    for name, allowed in (("rules", 0.002), ("logistic", 0.02), ("boosting", 0.10)):
        assert again[name]["cost"] == pytest.approx(saved[name]["cost_by_seed"][0], rel=allowed), name


def test_interval_and_paired_test_by_hand():
    assert mean_with_interval([1, 2, 3]) == {"mean": 2, "half_width": pytest.approx(4.302653 / 3**0.5, abs=1e-5)}
    gap = paired([2, 4, 7], [1, 2, 3])
    assert gap["mean"] == pytest.approx(7 / 3) and gap["p"] == pytest.approx(0.1181, abs=1e-3)
    assert paired([1, 2], [1, 2])["p"] == 1
