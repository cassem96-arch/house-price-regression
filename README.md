# House Price Regression

By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

What sale price should a buyer, seller, or assessor expect for a normal arm's-length house in Ames, Iowa? Linear regression on the log of sale price is the selected model. On 483 held-out normal sales it reaches R² 0.9390, RMSE $17,373.16, and MAE $11,987.06. A median-price baseline has test MAE $50,318.27.

Gradient boosting has a lower test RMSE ($16,621.34) and a higher cross-validated RMSE ($19,114.62 versus $16,994.76 for linear regression). The test set does not get to change the selection rule.

## Business question

The target is the recorded sale price, in dollars, of a typical Ames house. A buyer or listing agent can compare the prediction with a normal 2006–2010 sale. The inputs are property characteristics a buyer can observe, and the coefficients are associations in this sample.

## Data

The file is the Ames, Iowa assessor extract published for teaching by Dean De Cock (2011), covering residential sales from 2006 through 2010.

- Citation: De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).
- Download: [AmesHousing.txt](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) from the Journal of Statistics Education data archive.
- SHA-256: `6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc`
- The file is not in this repository. `train.py` downloads it and checks the digest. The paper's copyright covers the article text. This project uses the archive file by documented download and does not redistribute it.

The raw file has 2,930 sales and 82 columns. In the data dictionary, the token `NA` means the feature is absent (no alley, no basement, no garage, no pool, no fence), which is different from a blank unknown. The script preserves that distinction. Blank numeric fields that belong to a missing structure are filled with zero. Lot frontage is a real gap: 451 of the 2,412 modeled homes (18.7%) have no frontage, and the training-fold median fills it.

The modeling sample is normal sales. These sale conditions are excluded because they are not typical market prices:

| Sale condition | Homes excluded |
|---|---:|
| Partial | 245 |
| Abnorml | 190 |
| Family | 46 |
| Alloca | 24 |
| AdjLand | 12 |

That leaves 2,413 normal sales. De Cock's published note says homes with more than 4,000 square feet of above-grade living area are unusual. One normal sale crosses that line and is removed. The model uses 2,412 homes.

Sale prices in that sample run from $35,000 to $625,000. The median is $158,750, the mean is $175,327.41, and the skew is 1.595. Training-set skew is 1.652. The right tail is why every learner is fit to `log1p(SalePrice)` and scored after `expm1`, in dollars.

![Distribution of normal Ames sale prices](figures/price_distribution.png)

Among neighborhoods with at least 20 normal sales, NoRidge has the highest median ($301,750, n=66) and MeadowV the lowest ($89,375, n=34). Bar labels show the sample size for every neighborhood.

![Median sale price by neighborhood](figures/price_by_neighborhood.png)

The model uses 71 predictors. `Order` and `PID` are identifiers. `Sale Condition` only defines the sample. `Sale Type` is omitted because the question is about the house, not the deed. Year built and year remodeled become age at the time of sale. Garage car capacity correlates 0.887 with garage area, so only area is kept. Pieces that sum to a column already in the model (the leftover basement-area split, and first-floor area once living area and second-floor area are present) are dropped so one physical fact is not scored as several features.

## Method

The 2,412 sales are split at random with `test_size=0.2` and `random_state=42`, which yields 1,929 training rows and 483 test rows. Sale price is continuous, so this is a random split rather than a stratified classification split.

Imputation and encoding sit inside the pipeline and are refit on each training fold:

- Numeric columns use a median imputer. The linear model then standardizes every encoded column.
- Ordinal quality and condition fields use the most frequent training level, then a fixed worst-to-best order from the data dictionary.
- Nominal fields, including neighborhood, building subclass, month sold, and year sold, use the most frequent level and one-hot encoding. A level that never appears in training is ignored.

The comparison is a training-set median baseline, ordinary least squares, a random forest of 300 trees, and a histogram gradient boosting model of 300 iterations. Tree settings are library defaults aside from that iteration count and `random_state=42`. They were not searched, and they were not chosen from the test set.

Choice uses 5-fold shuffled cross-validation on the training set only (`random_state=42`). The selected model is the lowest mean validation RMSE in dollars. In the table, ± is the sample standard deviation of the five fold scores. The test set is scored once after that choice. R², RMSE, and MAE are all on the dollar scale.

## Results

| Model | CV R² | CV RMSE ($) | CV MAE ($) | Test R² | Test RMSE ($) | Test MAE ($) |
|---|---:|---:|---:|---:|---:|---:|
| Median baseline | -0.0604 ± 0.0227 | 71,775.11 ± 5,064.53 | 50,128.89 ± 2,131.93 | -0.0420 | 71,780.40 | 50,318.27 |
| Linear regression | 0.9404 ± 0.0052 | 16,994.76 ± 1,355.14 | 11,637.19 ± 611.00 | 0.9390 | 17,373.16 | 11,987.06 |
| Random forest | 0.8935 ± 0.0201 | 22,756.46 ± 3,602.17 | 14,403.34 ± 1,101.19 | 0.9196 | 19,940.64 | 13,806.50 |
| Gradient boosting | 0.9251 ± 0.0091 | 19,114.62 ± 2,521.46 | 12,801.36 ± 861.24 | 0.9441 | 16,621.34 | 11,560.08 |

Linear regression is the selected model. Its test MAE is 7.6% of the $158,750 median price. Test RMSE is $54,407.24 below the median baseline, a 75.8% reduction. The median absolute percentage error is 5.5%. Predictions land within 10% of the sale price for 77.2% of test homes and within 20% for 95.7%.

The baseline test R² is -0.0420. A constant training median does not track the test prices: its mean residual (actual minus predicted) is $14,412.09.

![Cross-validated and test RMSE](figures/model_comparison.png)

For the selected model, the mean test residual is $653.70, so the average bias is small beside the MAE. Misses are larger on expensive homes:

| Test price quartile | Homes | Price range | MAE ($) |
|---|---:|---|---:|
| Q1 lowest prices | 125 | $45,000 to $127,000 | 8,764.53 |
| Q2 | 117 | $127,500 to $157,000 | 8,675.95 |
| Q3 | 122 | $157,500 to $200,000 | 11,443.00 |
| Q4 highest prices | 119 | $200,500 to $468,000 | 19,185.33 |

The 95th percentile absolute error is $35,318.96. The largest absolute error is $117,370.22.

![Actual versus predicted prices, residuals, and the residual distribution](figures/diagnostics.png)

Permutation importance shuffles one test-set column at a time and measures the rise in RMSE. Above-grade living area (`Gr Liv Area`) increases test RMSE by $24,139.11. Overall quality adds $8,029.67, house age $6,096.55, and neighborhood $4,157.97. Neighborhood still moves the error when size and quality are left unchanged.

The largest standardized linear coefficients agree in direction. Per one standard deviation, holding the other encoded features fixed, living area is associated with an approximate 13.9% higher price, overall quality with 6.1% higher, house age with 5.5% lower, and overall condition with 4.6% higher. Those are associations in a log-price equation, not the effect of renovating a house. Neighborhood does not appear as a single coefficient because it is one-hot encoded; the shuffle result is the right summary for that group.

![Permutation importance for the selected linear model](figures/feature_effects.png)

Partial dependence over the central 90% of training values rises with living area and with overall quality. The dollar curve steepens because the fit is linear in log price, so an extra square foot adds more dollars when the predicted price is already high.

![Partial dependence of predicted price on living area and overall quality](figures/partial_dependence.png)

Fold scores, the longer importance list, and the library versions are in [`outputs/metrics.json`](outputs/metrics.json). That file was written by `python train.py` with Python 3.12.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, and matplotlib 3.11.2.

## Interpretation

On a normal Ames sale, price lines up with living area, material and finish quality, age, and neighborhood. The linear model cuts test MAE from $50,318.27 to $11,987.06. That is a useful check on a 2006–2010 Ames listing. Foreclosures, family transfers, and unfinished new houses were removed from the sample. Other cities and later years are outside this file.

Linear regression had the lowest cross-validated RMSE under these defaults. A search restricted to the training set could still reorder the tree models. That search is outside this comparison, so the test metrics are one look at the models as specified.

## Run

Python 3.12 and the pinned libraries in `requirements.txt`.

```bash
pip install -r requirements.txt
python train.py
```

The script refreshes `outputs/metrics.json` and the charts in `figures/`. `analysis.ipynb` is the same run with the figures and tables in notebook form. Regenerating the notebook requires Jupyter. `python train.py` is enough to reproduce the metrics.
