# European Power Imbalance Forecast

One hour before each 15-minute period, can public data predict whether the Dutch
imbalance price will settle above or below the day-ahead price?

**Yes, but only modestly.** Public data improves on the best simple baseline by about 4%. A follow-up with
fresher data reached 7%, but still needs confirming on new months. Most of the skill comes from what
TenneT publishes about the grid in near real time, not from day-ahead forecasts.

## Results

Each month from January to September 2026 was forecast using only results that were public before it
started.

| Forecast | Log loss | AUC | Drop in log loss (95% interval) |
|---|---|---|---|
| Hour of day (best simple baseline) | 0.650 | 0.60 | |
| **Main result:** logistic regression | 0.625 | 0.67 | 0.025 (0.014 to 0.036) |
| **Main result:** gradient boosting | 0.623 | 0.67 | 0.027 (0.018 to 0.036) |
| **Follow-up:** average of six models, fresher data | 0.604 | 0.70 | 0.046 (0.038 to 0.055) |

Log loss punishes confident wrong forecasts, so lower is better. AUC is how well a forecast ranks periods:
0.5 is a coin flip and 1 is perfect.

![Drop in log loss compared with hour of day, for every model](images/improvement.png)

- The imbalance price was above day-ahead in 38.5% of periods.
- TenneT's balance delta matters most. Without it, neither main model clearly beats hour of day.
- Fresher data helped far more than tuning or extra models.
- Recent errors in the load, wind and solar forecasts added almost nothing.

![Drop in log loss by month for the main result](images/by_month.png)

## How it was tested

- **Target:** 1 if the midpoint of the shortage and surplus prices is above the day-ahead price, otherwise 0.
- **Period:** 1 October 2025 to 30 September 2026, in 15-minute steps. The first three months are only
  used for training.
- **Walk-forward:** train on the past, forecast the next month, then roll forward. A gap keeps out
  results that were not public yet.
- **Main result:** features, models and settings were fixed before seeing any test scores.
- **Follow-up:** planned after seeing the main result. Its setup was fixed before seeing its own scores,
  and settings were tuned only on past data.
- **Leakage:** replacing everything unpublished at decision time with random numbers changed no feature.
- **Luck:** with random outcomes, the main models found nothing in 20 runs.

## Limitations

- **The skill is uneven.** Most of it is in periods where the shortage and surplus prices differ (39% of the
  test), which we only know afterwards. In the other periods, the main result is worse than hour of day and
  the follow-up only slightly better.
- **The follow-up uses the same test months as the main result,** so it needs confirming on new ones.
- **We charted the target for the whole year** before building the models, including the test months.
- **Publication times are assumed** from rules and documents, not recorded. If TenneT's readings came
  15 minutes later than stated, gradient boosting with fresher data would improve by 0.034 instead of 0.044.
- **Some data may have been revised.** We only have the latest versions, not what was visible at the time.
- **It covers one country and one year,** with nine test months.
- **It predicts direction, not size,** and says nothing about profit.

## Future work

- Redo the study with data from the
  [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) API.
- Add other countries and bidding zones, to see whether the result holds outside the Netherlands.
- Use more historical data, to test over several years and seasons. Day-ahead prices were hourly before
  1 October 2025, so older periods need separate handling.
- Run the follow-up unchanged on months after September 2026.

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

Then get the data, which is not included here:

1. From the [TenneT download page](https://www.tennet.eu/nl-en/markets/transparency/download-page-transparency),
   save settlement prices for 2025 and 2026 to `data/raw/tennet/`.
2. From the same page, save balance delta to `data/raw/balance_delta/`: "Balance delta" for October 2025 to
   March 2026, and "Balance delta high res" for April to September 2026.
3. Download the rest and check it:

```bash
python -m imbalance.download
python -m imbalance.quality
```

The notebooks can then be run in order.

## License

The code is under the [MIT License](LICENSE). The data belongs to its sources and keeps their terms.
