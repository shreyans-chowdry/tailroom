"""Build a local, self-contained risk report and machine-readable forecast ledger."""

import csv
import json
from pathlib import Path
import numpy as np
from risk import MODELS, PORTFOLIOS, SECTORS, evaluate, load


def main():
    dates, returns, checksum = load()
    report = {"sha256": checksum, "sectors": SECTORS, "books": {}}
    with open("forecasts.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["portfolio", "date", "loss_pct", "model", "var_pct", "es_pct", "breach"]
        )
        for name, weights in PORTFOLIOS.items():
            days, y, f, parts, metrics = evaluate(dates, returns, weights)
            for model, (var, es) in zip(MODELS, f, strict=True):
                writer.writerows(
                    (name, d, round(v, 6), model, round(q, 6), round(e, 6), int(v > q))
                    for d, v, q, e in zip(days, y, var, es, strict=True)
                )
            report["books"][name] = dict(weights=weights, metrics=metrics)
            print(
                name,
                len(y),
                [(k, m["breaches"], round(m["score"], 5)) for k, m in metrics.items()],
            )
            # Store all trading days for interactive zoom and attribution.
            report["books"][name]["series"] = (
                np.column_stack([days.astype(int), y, f[:, 0].T, f[:, 1].T, parts])
                .round(6)
                .tolist()
            )
    summary = {
        k: {a: b for a, b in v.items() if a != "series"}
        for k, v in report["books"].items()
    }
    Path("summary.json").write_text(
        json.dumps(dict(sha256=checksum, results=summary), indent=2) + "\n"
    )
    template = Path("report.html").read_text()
    Path("index.html").write_text(
        template.replace("/*DATA*/", json.dumps(report, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
