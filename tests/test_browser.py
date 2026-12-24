"""Drive the live page and, once recorded, the static replay."""

import functools
import http.server
import re
import threading
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
REPLAY = Path(__file__).resolve().parent.parent / "docs" / "demo"
READY = "body[data-state=ready]"
SLOW = 180_000
STEPS = [  # scenario, reviews a day and view at each step of the guided demo
    ("late", "20", "morning"), ("late", "20", "later"), ("late", "20", "truth"), ("late", "20", "truth"),
    ("late", "4", "truth"), ("fill", "20", "truth"), ("reviews", "20", "truth"), ("prompt", "20", "truth"),
]


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        for options in ({}, {"channel": "chrome"}):
            try:
                browser = p.chromium.launch(**options)
                break
            except playwright.Error:
                continue
        else:
            pytest.skip("no browser installed")
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def replay_link():
    if not (REPLAY / "recording.json").exists():
        pytest.skip("not recorded yet: make record")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=REPLAY.parent))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/demo/"
    server.shutdown()
    server.server_close()


def new_page(browser, **options):
    page = browser.new_page(**options)
    page.set_default_timeout(SLOW)
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    return page


@pytest.fixture(params=[(1366, 850), (390, 844)], ids=["desktop", "phone"])
def page(browser, request):
    width, height = request.param
    page = new_page(browser, viewport={"width": width, "height": height}, reduced_motion="reduce")
    yield page
    page.close()
    assert not page.problems


def open_ready(page, link):
    page.goto(link)
    page.wait_for_selector(READY)


def no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def headline(page):
    return page.locator("#headline").inner_text()


def test_opens_at_the_top_and_fits(page, link):
    open_ready(page, link)
    assert page.evaluate("scrollY") == 0 and no_sideways_scroll(page)
    assert page.locator("#replay-notice").is_hidden()


def test_capacity_slider_changes_reviews_cost_and_missed_fraud(page, link):
    open_ready(page, link)
    parts = ["#headline", "#facts", "#queue-plot svg", "#week-plot svg", "#cost-plot svg", "#list-table"]
    before = [page.locator(part).inner_html() for part in parts]
    page.locator("#capacity").focus()
    page.keyboard.press("Home")
    assert page.locator("#capacity-text").inner_text() == "0"
    assert page.locator("#capacity-again").input_value() == "0"
    assert "no review line" in page.locator("#queue-note").inner_text()
    assert page.locator(".mark-caught, .mark-honest").count() == 2  # only the two in the legend
    assert all(page.locator(part).inner_html() != old for part, old in zip(parts, before, strict=True))


def test_later_views_show_more_missed_fraud(page, link):
    open_ready(page, link)
    assert "missed" not in headline(page).replace("Nobody knows yet what was missed.", "")
    missed = []
    for name in ("30 days later", "The truth"):
        page.get_by_role("radio", name=name).check()
        missed.append(int(re.search(r"(\d+) missed", headline(page))[1]))
        assert page.locator("#queue-plot .mark-missed").count() == missed[-1]
    assert 0 < missed[0] < missed[1]
    assert "Pattern" in page.locator("#list-table").inner_text() and no_sideways_scroll(page)


def walk_the_guide(page, live):
    page.locator("#guide-start:enabled").click()
    for number, (scenario, capacity, view) in enumerate(STEPS, start=1):
        page.get_by_text(f"Step {number} of {len(STEPS)}").wait_for()
        page.wait_for_function("document.querySelector('#guide-text').textContent.length > 40")
        assert page.locator("#scenario").input_value() == scenario, f"step {number}"
        assert page.locator("#capacity-text").inner_text() == capacity, f"step {number}"
        assert page.locator("input[name=view]:checked").input_value() == view, f"step {number}"
        assert not re.search("undefined|NaN", page.locator("body").inner_text())
        assert no_sideways_scroll(page)
        assert live or (
            "Recorded replay" in page.locator("#guide-count").inner_text()
            and page.locator("#replay-notice").bounding_box()["y"] == pytest.approx(0, abs=1)
        )
        page.locator("#guide-next:enabled").click()
    assert page.locator("#guide").is_hidden()


def test_guided_demo_live(page, link):
    open_ready(page, link)
    walk_the_guide(page, live=True)


def test_guided_demo_replay(page, replay_link):
    page.goto(replay_link)
    assert page.locator("#replay-notice").is_visible()
    page.wait_for_selector(READY)
    assert page.evaluate("scrollY") == 0
    walk_the_guide(page, live=False)


def test_every_scenario_works_in_the_replay(browser, replay_link):
    page = new_page(browser)
    open_ready(page, replay_link)
    for name in page.locator("#scenario option").evaluate_all("all => all.map((one) => one.value)"):
        page.locator("#scenario").select_option(name)
        page.wait_for_selector(READY)
        assert page.locator("tr[data-now]").count() == 1
    page.close()
    assert not page.problems


def test_guided_demo_with_motion_and_slow_answers(browser, link):
    """Every request takes 0.7 s more."""
    page = new_page(browser)

    def delay(route):
        page.wait_for_timeout(700)
        route.continue_()

    page.route("**/api/*", delay)
    page.goto(link)
    walk_the_guide(page, live=True)
    page.close()
    assert not page.problems


def test_slow_answers_never_replace_newer_ones(browser, link):
    """Delay the first choice so it arrives after the second one."""
    page = new_page(browser)
    open_ready(page, link)

    def delay(route):
        page.wait_for_timeout(1500)
        route.continue_()

    page.route("**/api/frozen.json", delay)
    page.locator("#scenario").select_option("frozen")
    page.locator("#scenario").select_option("rules")
    page.wait_for_selector(READY)
    page.wait_for_timeout(3000)
    assert "Fixed rules" in page.locator("tr[data-now]").inner_text()
    page.close()


def test_server_problem_is_explained_and_recoverable(browser, link):
    page = new_page(browser)
    open_ready(page, link)
    page.route("**/api/fill.json", lambda route: route.fulfill(status=500, json={"error": "Something broke."}))
    page.locator("#scenario").select_option("fill")
    page.wait_for_selector("body[data-state=error]")
    assert "Something broke. Choose again" in page.locator("#problem").inner_text()
    page.unroute("**/api/fill.json")
    page.locator("#scenario").select_option("rules")
    page.wait_for_selector(READY)
    assert page.locator("#problem").is_hidden()
    page.close()


def test_keyboard_reaches_the_view_buttons_and_escape_closes_the_guide(browser, link):
    page = new_page(browser)
    open_ready(page, link)
    page.locator("input[name=view]:checked").focus()
    page.keyboard.press("ArrowRight")
    assert "30 days later" in headline(page)
    page.locator("#guide-start").click()
    page.wait_for_selector(READY)
    page.keyboard.press("Escape")
    assert page.locator("#guide").is_hidden()
    assert page.evaluate("document.activeElement.id") == "guide-start"
    page.close()
