"""Copy numbers from results/*.json into the tables in the README and docs.

  python -m bench.report           rewrite the tables
  python -m bench.report --check   fail if a table no longer matches its result file
"""
from __future__ import annotations

import json
import re
import sys

from bench.common import RESULTS, ROOT

DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "benchmarks.md"]
FILES = ["models", "delay", "selective", "drift", "capacity"]
MODELS = {"boosting": "Gradient boosting", "logistic": "Logistic regression", "rules": "Fixed rules"}
README_ROWS = [  # name in the README, result file, condition
    ("**Labels 21 days late, some never** (the normal case)", "delay", "21 days"),
    ("Every label the next morning", "delay", "every label, next morning"),
    ("Labels 90 days late", "delay", "90 days"),
    ("Late labels, always fill the queue", "delay", "21 days, always fill the queue"),
    ("Late labels, never retrained", "drift", "drift, never"),
    ("Labels only from reviews", "selective", "reviews only, unknown = honest, 0% random"),
    ("Only from reviews, 30% of them random", "selective", "reviews only, unknown = honest, 30% random"),
    ("Late labels, logistic regression", "models", "logistic"),
    ("Late labels, fixed rules", "models", "rules"),
]


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def number(value: dict, digits: int = 2) -> str:
    return f"{value['mean']:.{digits}f} ± {value['half_width']:.{digits}f}"


def percent(value: dict) -> str:
    return f"{value['mean'] * 100:.0f}% ± {value['half_width'] * 100:.0f}"


def dollars(value: dict, digits: int = 0) -> str:
    return f"${value['mean']:,.{digits}f} ± {value['half_width']:.{digits}f}"


def change(value: dict) -> str:
    sign = "+" if value["mean"] >= 0 else "−"
    return f"{sign}${abs(value['mean']):,.0f} ± {value['half_width']:.0f}"


def p_value(value: dict) -> str:
    p = value["p"]
    return "under 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def table(heads: list[str], rows: list[list[str]]) -> str:
    lines = [heads, ["---"] + ["---:"] * (len(heads) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main_table() -> str:
    rows = []
    for title, file, name in README_ROWS:
        m = read(file)["conditions"][name]["metrics"]
        rows.append([title, dollars(m["cost"]), percent(m["value_caught"]), number(m["pr_auc"]),
                     number(m["recall_at_1pct"]), number(m["expected_over_actual"])])
    references = read("models")["references"]
    rows.append(["Perfect reviewer, same capacity", dollars(references["perfect reviewer"]), *["–"] * 4])
    rows.append(["Review nothing", dollars(references["review nothing"]), "0%", *["–"] * 3])
    return table(["What the model learned from", "Cost per 1,000 payments", "Fraud value stopped", "PR-AUC",
                  "Recall at 1% FPR", "Expected ÷ actual fraud"], rows)


def quality_table(file: str) -> str:
    rows = []
    for name, one in read(file)["conditions"].items():
        m = one["metrics"]
        rows.append([MODELS.get(name, name), number(m["pr_auc"]), number(m["recall_at_1pct"]),
                     number(m["expected_over_actual"]), number(m["calibration_error"]), percent(m["frauds_caught"]),
                     percent(m["value_caught"]), number(m["reviews_per_day"], 1)])
    return table(["Condition", "PR-AUC", "Recall at 1% FPR", "Expected ÷ actual", "Calibration error",
                  "Frauds caught", "Value stopped", "Reviews a day"], rows)


def cost_table(file: str) -> str:
    result = read(file)
    first = result["compared_with"]
    rows = []
    for name, one in result["conditions"].items():
        m, gap = one["metrics"], one[f"minus {first}"]["cost"]
        same = name == first
        rows.append([MODELS.get(name, name), dollars(m["cost"]), f"${m['cost_missed']['mean']:,.0f}",
                     f"${m['cost_reviews']['mean']:,.0f}", "reference" if same else change(gap),
                     "–" if same else p_value(gap)])
    return table(["Condition", "Cost per 1,000", "of which missed fraud", "of which reviews",
                  "Paired difference", "p"], rows)


def seen_table() -> str:
    rows = []
    for title, file, name in README_ROWS:
        m = read(file)["conditions"][name]["metrics"]
        rows.append([title.replace("*", ""), percent(m["caught_as_seen_next_morning"]),
                     percent(m["caught_as_seen_30_days_later"]), percent(m["frauds_caught"])])
    return table(["Condition", "Seen the next morning", "Seen 30 days later", "True"], rows)


def random_table() -> str:
    rows = []
    for name, one in read("selective")["conditions"].items():
        m = one["metrics"]
        if m["random_reviews"]["mean"]:
            rows.append([name, f"{m['random_reviews']['mean']:.0f}", f"{m['frauds_found_at_random']['mean']:.1f}"])
    return table(["Condition", "Random reviews in 105 days", "Frauds they found"], rows)


def extra_table(file: str) -> str:
    return table(["Comparison", "Cost per 1,000", "p"],
                 [[name, change(gap), p_value(gap)] for name, gap in read(file)["extra_comparisons"].items()])


def late_table() -> str:
    rows = [[name, dollars(one["metrics"]["late_cost"]), number(one["metrics"]["late_pr_auc"])]
            for name, one in read("drift")["conditions"].items()]
    return table(["Condition", "Cost per 1,000, days 104 to 149", "PR-AUC, days 104 to 149"], rows)


def capacity_table() -> str:
    conditions = sorted(read("capacity")["conditions"].items(), key=lambda item: int(item[0]))
    rows = []
    for name, one in conditions:
        m = one["metrics"]
        rows.append([name, number(m["reviews_per_day"], 1), dollars(m["cost"]),
                     dollars(m["cost_if_model_unchanged"]), percent(m["value_caught"])])
    return table(["Places a day", "Places used", "Cost, model taught by this queue",
                  "Cost, model taught by a queue of 20", "Value stopped"], rows)


def price_table() -> str:
    conditions = read("models")["conditions"]
    prices = [key for key in conditions["boosting"]["metrics"] if key.startswith("cost, ")]
    return table(["Prices"] + [MODELS[name] for name in conditions],
                 [[key.removeprefix("cost, ")] + [dollars(one["metrics"][key]) for one in conditions.values()]
                  for key in prices])


def runs_table() -> str:
    rows = []
    for name in FILES:
        about = read(name)["about"]
        before, after = about["load_average_before_and_after"]
        rows.append([f"`results/{name}.json`", about["date"][:16].replace("T", " "), f"`{about['commit']}`",
                     f"{about['seconds']} s", f"{before} → {after}"])
    return table(["File", "Date (UTC)", "Commit", "Time", "Load average"], rows)


TABLES = {
    "main": main_table, "seen": seen_table, "random": random_table, "late": late_table, "capacity": capacity_table,
    "prices": price_table, "runs": runs_table,
    **{f"{file}-quality": lambda file=file: quality_table(file) for file in ("models", "delay", "selective", "drift")},
    **{f"{file}-cost": lambda file=file: cost_table(file) for file in ("models", "delay", "selective", "drift")},
    **{f"{file}-extra": lambda file=file: extra_table(file) for file in ("selective", "drift")},
}
BLOCK = re.compile(r"(<!-- table:([\w-]+) -->\n).*?(<!-- end -->)", re.DOTALL)


def main() -> None:
    check = "--check" in sys.argv
    wrong = []
    for document in DOCUMENTS:
        text = document.read_text()
        fresh = BLOCK.sub(lambda found: f"{found[1]}{TABLES[found[2]]()}\n{found[3]}", text)
        if fresh != text and check:
            wrong.append(document.name)
        elif fresh != text:
            document.write_text(fresh)
    if wrong:
        raise SystemExit(f"Tables differ from results/ in: {', '.join(wrong)}. Run: python -m bench.report")
    print("Tables match the result files." if check else "Tables written.")


if __name__ == "__main__":
    main()
