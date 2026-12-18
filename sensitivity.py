"""How sensitive is the balanced portfolio to different historical lookbacks?"""

import csv
import numpy as np
from risk import MODELS, forecasts, load

if __name__ == "__main__":
    dates, panel, _ = load()
    loss = -panel.mean(axis=1)
    with open("sensitivity.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["sessions", "model", "period", "observations", "breaches", "quantile_loss"]
        )
        for window in [250, 500, 1000]:
            for name, (var, _) in zip(MODELS, forecasts(loss, window), strict=True):
                for start, end in [
                    ("1990", "2008"),
                    ("2008", "2020"),
                    ("2020", "2026"),
                ]:
                    mask = (dates[window:] >= start) & (dates[window:] < end)
                    residual = (loss[window:] - var)[mask]
                    hits = residual > 0
                    writer.writerow(
                        [
                            window,
                            name,
                            start + "-" + str(int(end) - 1),
                            len(hits),
                            int(hits.sum()),
                            round(np.mean((hits - 0.01) * residual), 6),
                        ]
                    )
