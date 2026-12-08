"""Stage 5: write the README numbers from results/*.json, so the README cannot drift from the runs.

Replaces the text between the markers in README.md. Run with --check to fail when the README is out
of date instead of rewriting it.
"""

from __future__ import annotations

import argparse
import re
import sys

from anomaly_detection_for_transactions.run import ROOT, read_json

ORDER = ["amount", "iforest", "iforest_pca", "ecod", "lgbm", "combined", "combined3", "reserve"]
CURVE = ["amount", "iforest", "lgbm", "combined", "reserve"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main_queue(period: dict, cap: int) -> dict[str, dict]:
    return {n: next(q for q in s["queues"] if q["capacity_per_shift"] == cap)
            for n, s in period["scorers"].items()}


def period_table(period: dict, cap: int, shift_h: float) -> str:
    q = main_queue(period, cap)
    rows = [["Random pick (expected)", f"{pct(period['random_expected_precision'] * cap * period['shifts'] / period['frauds'])}",
             pct(period["random_expected_precision"]), pct(period["random_expected_precision"])]]
    for n in ORDER:
        s, m = period["scorers"][n], q[n]
        lo, hi = m["recall_ci95"]
        rows.append([s["label"], (f"**{m['frauds_caught']} of {m['frauds_total']}** ({pct(m['recall'])}, "
                     f"{pct(lo)} to {pct(hi)})"), pct(m["precision"]),
                     "not a single score" if s["average_precision"] is None else f"{s['average_precision']:.3f}"])
    head = ["Scorer", f"Frauds caught by a queue of {cap} per {shift_h:g}-hour shift (recall, 95% interval)",
            "Share of the queue that is fraud (precision)", "Average precision over the whole period"]
    return table(head, rows)


def curve_table(period: dict, shift_h: float) -> str:
    caps = [q["capacity_per_shift"] for q in period["scorers"]["lgbm"]["queues"]]
    rows = []
    for cap in caps:
        q = main_queue(period, cap)
        rows.append([f"{cap} per {shift_h:g}-hour shift ({cap * period['shifts']} in all)"]
                    + [f"{q[n]['frauds_caught']} ({pct(q[n]['precision'])})" for n in CURVE])
    head = ["Review capacity"] + [period["scorers"][n]["label"] for n in CURVE]
    return table(head, rows)


def overlap_lines(e: dict) -> str:
    labels = {n: s["label"] for n, s in e["test"]["scorers"].items()}
    rows = []
    for o in e["overlap_test"]:
        a, b = o["pair"]
        rows.append([f"{labels[a]} and {labels[b]}", str(o["both"]), str(o["only_first"]), str(o["only_second"]),
                     str(o["neither"])])
    head = ["Pair (first and second)", "Caught by both", "Only by the first", "Only by the second", "By neither"]
    return table(head, rows)


def shift_table(period: dict, cap: int) -> str:
    rows = [[f"hour {r['hours'][0]:g} to {r['hours'][1]:g}", f"{r['transactions']:,}", str(r["frauds"]),
             str(r["caught"]["iforest"]), str(r["caught"]["lgbm"]), str(r["caught"]["combined"])]
            for r in period["per_shift"]]
    return table(["Shift", "Transactions", "Frauds", f"Caught by isolation forest (top {cap})",
                  f"Caught by LightGBM (top {cap})", f"Caught by rank average (top {cap})"], rows)


def split_table(d: dict, t: dict) -> str:
    rows = []
    for name, label in [("train", "Training"), ("valid", "Validation"), ("test", "Test")]:
        s = d[name]
        rows.append([label, f"hour {s['hours'][0]:g} to {s['hours'][1]:g}", f"{s['transactions']:,}",
                     f"{s['frauds']:,}", f"{100 * s['fraud_rate']:.2f}%"])
    return table(["Period", "Hours since the first transaction", "Transactions", "Frauds", "Fraud rate"], rows)


def examples_block(x: dict) -> str:
    out = []
    for ex in x["examples"]:
        out.append(f"- Position {ex['queue_position']} of {x['capacity_per_shift']} in its shift "
                   f"(hour {ex['hours_since_start']:g}); actually **{ex['actual']}**.")
        for r in ex["reasons"]:
            out.append(f"  - {r['sentence']}")
    c = x["top3_feature_counts"]
    top = ", ".join(f"{f} {n} times" for f, n in list(c["counts"].items())[:5])
    out.append("")
    out.append(f"Across all {c['flagged']} transactions in the test queue, the features that appear most often among "
               f"the top three reasons are {top}.")
    return "\n".join(out)


def build() -> dict[str, str]:
    d, u, t, e, x = (read_json(n) for n in
                     ("data.json", "unsupervised.json", "train.json", "eval.json", "reason_examples.json"))
    cap, shift_h = e["main_capacity_per_shift"], e["shift_hours"]
    test, valid = e["test"], e["valid"]
    q = main_queue(test, cap)
    test_hours = round(48 - d["split_hours"]["valid_end"])
    total = cap * test["shifts"]
    headline = (
        f"On the held-out test period ({test['transactions']:,} transactions over the last "
        f"{test_hours:g} hours of the two days, "
        f"{test['frauds']} of them fraud), a review queue of {cap} per {shift_h:g}-hour shift ({total} in all) "
        f"filled by the isolation forest alone catches {q['iforest']['frauds_caught']} of them "
        f"({pct(q['iforest']['recall'])}). Filled by the supervised LightGBM model it catches "
        f"{q['lgbm']['frauds_caught']} ({pct(q['lgbm']['recall'])}), and by the rank average of the two "
        f"{q['combined']['frauds_caught']} ({pct(q['combined']['recall'])}). Largest amounts first catches "
        f"{q['amount']['frauds_caught']}, and a random pick would catch about "
        f"{test['random_expected_precision'] * total:.1f}."
    )
    results = "\n\n".join([
        period_table(test, cap, shift_h),
        ("The same queues at other capacities, on the test period. Each cell is the number of frauds caught, "
        "with the share of the queue that is fraud in brackets."),
        curve_table(test, shift_h),
        (f"Which frauds each scorer puts in the {cap}-per-shift queue on the test period. The unsupervised "
        "models never saw a label, so frauds that only they catch are the ones a label-trained model would miss."),
        overlap_lines(e),
        ("The validation period, measured the same way. LightGBM's stopping point was chosen on this period, so "
        "its numbers here are slightly flattering; the test period above was not used for any choice."),
        period_table(valid, cap, shift_h),
        ("Shift by shift, validation and test periods together, with the queue of each shift scored on its own. "
         "The first validation shift starts at hour 26, so it covers only two hours."),
        shift_table({"per_shift": valid["per_shift"] + test["per_shift"]}, cap),
        (f"The periods. The split is by time: every model is fitted on the first {d['split_hours']['train_end']:g} "
        "hours and judged on later hours."),
        split_table(d, t),
        table(["Training run", "Measured"], [
            ["LightGBM rounds kept (early stopping on validation average precision)",
             f"{t['best_iteration']} of {t['rounds_run']} run"],
            ["Validation average precision at the kept round", f"{t['valid_ap_at_best']:.3f}"],
            ["LightGBM training time", f"{t['seconds']:.1f} seconds on {t['environment']['threads']} CPU threads"],
            ["Isolation forest fit and score", f"{u['timings']['isolation_forest_fit_and_score_s']:.1f} seconds"],
            ["ECOD fit and score", f"{u['timings']['ecod_fit_and_score_s']:.1f} seconds"],
        ]),
    ])
    return {"headline": headline, "results": results, "examples": examples_block(x)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = text
    for key, body in build().items():
        pattern = re.compile(rf"(<!-- {key}:start -->\n).*?(<!-- {key}:end -->)", re.DOTALL)
        if not pattern.search(new):
            sys.exit(f"README is missing the {key} markers")
        new = pattern.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), new)
    if args.check:
        sys.exit(0 if new == text else "README is out of date; run scripts/make_tables.py")
    readme.write_text(new)
    print("README tables written")


if __name__ == "__main__":
    main()
