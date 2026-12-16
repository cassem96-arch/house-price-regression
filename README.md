# House Price Regression
By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

Predict home sale price from size, rooms, age, distance to city, and garage.

## Data
4,000 synthetic homes, generated in `train.py` with a fixed seed (fully reproducible, no external download). Saved to `data.csv`.

## Method
- 80/20 train/test split (stratified for classification)
- Two models compared with scikit-learn
- Metrics saved to `metrics.json`, charts in `charts.png`

## Results (test set)
| Model | r2 | rmse | mae |
|---|---|---|---|
| linear_regression | 0.9068 | 29769.1 | 24283.58 |
| random_forest | 0.8838 | 33247.73 | 26892.17 |

![Charts](charts.png)

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Next steps
Tune thresholds/hyperparameters, add cross-validation, try gradient boosting, and test on a real public dataset.
