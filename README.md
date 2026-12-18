# Tailroom · Portfolio risk under stress

**Can a model get the average breach rate right while missing clusters of losses?** On an equal mix of ten US industries, filtered historical simulation came close to its 1% target. It still failed the independence test. That distinction matters when several bad days arrive together.

![Interactive risk report with a stress-window view and sector attribution](preview.png)

## Reproduce the experiment

Python 3.11+ and NumPy. Run from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python run.py
python sensitivity.py
```

Open **index.html** in a browser. Switch among three portfolios, three models and four windows. Inspect a trading day by moving over the plot or using the arrow keys. The worst day is decomposed by sector. The diagnostics table always covers the full sample.

The [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html) provides daily value-weighted industry returns. The first run downloads the archive. To reuse an earlier vintage, place it in industry.zip before running. Compare its SHA-256 with summary.json. The source can revise historical observations. The raw file, per-day forecasts.csv and derived interactive report stay local.

## Findings for 9,067 trading days, 1990–2025

Balanced portfolio, 10% per industry, rebalanced daily. One-day 99% loss thresholds. Quantile loss is measured in percentage points. Lower is better.

| Model | Breaches | Rate | Mean quantile loss | Coverage p | Independence p |
|---|---:|---:|---:|---:|---:|
| Historical simulation | 127 | 1.40% | 0.04270 | 0.00030 | <0.001 |
| EWMA Gaussian | 189 | 2.08% | 0.03548 | <0.001 | <0.001 |
| Filtered simulation | 80 | 0.88% | 0.03436 | 0.250 | 0.00595 |

Filtered simulation reduced mean quantile loss by 19.5% versus historical simulation. A paired moving-block bootstrap put the 95% interval for the score difference at −0.01450 to −0.00375. Its coverage test does not reject the 1% rate at 5%, but the independence result rejects independent breaches. The Gaussian model improved average loss while producing the most breaches. Ranking by a single metric hides that trade-off.

**Robustness.** See [sensitivity.csv](sensitivity.csv) for 27 comparisons across lookbacks and eras. In 2020–25 the filtered model produced 19 breaches with 250 days and 12 with 500 or 1,000. Small tail samples make results sensitive to the empirical quantile convention.

## Design and limitations

- The parser selects the value-weighted panel, verifies column order and rejects missing sentinels and duplicate dates. The 1985–89 observations initialize volatility and rolling windows. A test changes future returns and checks that earlier forecasts remain identical.
- Loss is the negative weighted daily return. For date t, estimation ends at t−1. Historical VaR is the smallest of the worst five losses in 500 days. ES is their mean. The alternative windows use the ceiling of 1% of the sample. Breaches are strictly above VaR.
- EWMA uses zero mean and decay 0.94, starting at 1 percentage point of daily volatility. Filtered simulation divides each loss by its own prior volatility, estimates the empirical tail and rescales by the latest forecast volatility.
- Diagnostics use Kupiec unconditional coverage and Christoffersen first-order independence likelihood ratios with asymptotic chi-square reference distributions. Rare transitions can make the approximation unreliable. ES on breach days is descriptive. Quantile scores evaluate VaR only.
- The bootstrap resamples paired daily score differences in circular 20-session blocks, 1,000 replicates, seed 42. Dependence beyond that horizon and multiple comparisons are limitations.
- Portfolio weights are illustrative. No costs, leverage, execution or liquidity constraints. This is historical research on revised data, not a live trading system.
