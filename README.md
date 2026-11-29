# European Power Imbalance Forecast

One hour before each 15-minute period, can public data predict whether the Dutch
imbalance price will settle above or below the day-ahead price?

Study period: 1 October 2025 to 30 September 2026, in 15-minute steps.

Work in progress. No results yet.

## Data

| Data | Source |
|---|---|
| Imbalance settlement prices, balance delta | [TenneT](https://www.tennet.eu/nl-en/markets/transparency/download-page-transparency) |
| Day-ahead prices | [Energy-Charts](https://api.energy-charts.info), from Bundesnetzagentur / SMARD.de, CC BY 4.0 |
| Day-ahead load, wind and solar forecasts, actual load, wind and solar | [Energy-Charts](https://api.energy-charts.info) |

## When the data becomes public

Each forecast is made one hour before its 15-minute period starts, so it may only use
values that were already public by then.

| Data | Assumed public | Basis |
|---|---|---|
| Day-ahead load forecast | 10:00 the day before | EU 543/2013, Art. 6: two hours before the 12:00 gate closure |
| Day-ahead price | 13:00 the day before | EU 543/2013, Art. 12: one hour after gate closure |
| Day-ahead wind and solar forecast | 18:00 the day before | EU 543/2013, Art. 14 |
| Imbalance settlement prices | Midnight at the end of the next day | TenneT: set and published after 10:00 the next day, no stated deadline |
| Balance delta | 2 minutes after the period ends | TenneT |
| Actual load, wind and solar | One hour after the period ends | EU 543/2013, Art. 6 and 16 |

Times are Dutch local time. These are deadlines or cautious assumptions, not recorded
publication times. Actual values can be corrected after they are first published, and we only
have the latest version.

TenneT replaced its one-minute balance delta with a 12-second one. We use the one-minute files
for October 2025 to March 2026 and the 12-second files from April 2026.

Sources: [Regulation (EU) 543/2013](https://eur-lex.europa.eu/eli/reg/2013/543/oj),
[TenneT Imbalance Pricing System](https://tennet-drupal.s3.eu-central-1.amazonaws.com/default/2024-10/Imbalance%20Pricing%20System.pdf),
[TenneT balance delta](https://www.tennet.eu/nl-en/markets/transparency/current-network-data/balance-delta-12-seconds).

## Notebooks

- [Target and baseline forecasts](notebooks/01_target_and_baselines.ipynb)
- [Features and leakage test](notebooks/02_features_and_leakage.ipynb)
- [Models and walk-forward validation](notebooks/03_models.ipynb)
- [Overfitting checks](notebooks/04_overfitting.ipynb)
- [Fresher data and more models](notebooks/05_improvements.ipynb)

## Setup

```bash
mamba create -n imbalance python=3.12 llvm-openmp
mamba activate imbalance
uv pip install --python "$CONDA_PREFIX/bin/python" -e . --group dev
python -m pytest
```
