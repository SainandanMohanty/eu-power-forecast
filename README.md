# European Power Imbalance Forecast

One hour before each 15-minute period, can public data predict whether the Dutch
imbalance price will settle above or below the day-ahead price?

Study period: 1 October 2025 to 30 September 2026, in 15-minute steps.

Work in progress. No results yet.

## Setup

```bash
mamba create -n imbalance python=3.12
mamba activate imbalance
uv pip install --python "$CONDA_PREFIX/bin/python" -e . --group dev
python -m pytest
```
