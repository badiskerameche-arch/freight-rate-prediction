# Freight Rate Prediction

Predicts the posted rate of a freight load.

## Project Structure
```text
Freight-Rate-Prediction/
├── data/                        # challenge CSV files (not committed)
├── notebooks/freight_rate.ipynb # full analysis
├── src/train.py                 # trains the final model, writes predictions
├── scorer_results/              # December chart
├── score.py
├── requirements.txt
└── validation_predictions.csv
```

## How to Run
1. Put the challenge CSV files in `data/`.
2. `pip install -r requirements.txt`
3. `python src/train.py`
4. `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv`

## Approach
- Target: log of rate per mile.
- Model: Ridge (captures the time trend) + HistGradientBoosting on its residuals.
- Time-based validation only, no random split.
- `quote_signal` excluded: its relationship with price flips between months.
- Negative weights treated as sign errors; rate outliers removed from training only.

## Backtest Results (outlier rows excluded)
| Train | Test | MAE | MAPE |
|---|---|---|---|
| Jan–Jul | Aug–Sep | $41.78 | 1.78% |
| Jan–Aug | Sep–Oct | $47.93 | 2.00% |

## Limitations 
- Including the flagged outlier rows raises MAE to about $92–104.