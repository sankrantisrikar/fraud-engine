import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from fraud import view
from fraud.server import ROUTES, STATIC
from fraud.view import CAPACITIES, build, options, payments


def ask(link, path):
    try:
        with urllib.request.urlopen(link + path) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.read()


def test_routes_and_refusals(link):
    assert json.loads(ask(link, "api/options.json")[1])["capacities"] == CAPACITIES
    assert b"Fraud Engine" in ask(link, "")[1]
    for path in ("api/nothing.json", "../view.py", "%2e%2e/view.py", "app.py"):
        assert ask(link, path)[0] == 404


def test_same_scenario_asked_twice_is_computed_once(link, monkeypatch):
    build.cache_clear()
    calls = []
    monkeypatch.setattr(view, "Replay", lambda *args, real=view.Replay: calls.append(1) or real(*args))
    together = [threading.Thread(target=ask, args=(link, "api/rules.json")) for _ in range(4)]
    for one in together:
        one.start()
    for one in together:
        one.join()
    assert len(calls) == 1


@pytest.fixture(scope="module")
def late():
    return build("late")


def test_page_counts_agree_with_the_marks_drawn(late):
    """The page draws marks from the rows and text from the counts. Both must tell the same story."""
    for day in late["days"]:
        fraud = np.array(day["pattern"]) > 0
        report = np.array(day["report"])
        for k in range(len(CAPACITIES)):
            looked = (np.array(day["reviewed"]) >> k) & 1 == 1
            assert looked.sum() == day["reviews"][k] <= CAPACITIES[k]
            assert (looked & fraud).sum() == day["caught"][k]
            for name, wait in (("known_morning", 1), ("known_later", 30)):
                assert (fraud & (looked | ((report >= 0) & (report <= wait)))).sum() == day[name][k]
        assert fraud.sum() == day["frauds"]


def test_weeks_and_days_add_up_to_the_whole(late):
    for part in (late["days"], late["weeks"]):
        for name in ("reviews", "caught", "known_morning", "known_later"):
            assert np.sum([one[name] for one in part], axis=0).tolist() == late["whole"][name]
        assert sum(one["frauds"] for one in part) == late["whole"]["frauds"]


def test_no_reviews_costs_all_the_fraud(late):
    world, _ = payments()
    rows = world.fraud & (world.day >= options()["first_day"])
    assert late["cost"]["total"][0] == pytest.approx((world.amount[rows] + 15).sum() / 105, abs=1)
    assert late["cost"]["reviews"][0] == 0
    assert all(best <= cost for best, cost in zip(late["cost"]["perfect"], late["cost"]["total"], strict=True))


def test_every_route_answers(link):
    assert all(ask(link, path[1:])[0] == 200 for path in ROUTES)


def test_replay_uses_the_current_page():
    """After changing the page, record again: make record."""
    replay = STATIC.parent.parent / "docs" / "demo"
    for name in ("app.js", "style.css"):
        assert (replay / name).read_bytes() == (STATIC / name).read_bytes()
