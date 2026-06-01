```markdown
# 🛒 Store Item Demand Forecasting using Optimized LightGBM

## 🎯 Project Overview
Accurate inventory management and demand forecasting are critical operations for global retail systems. This project implements a high-performance Machine Learning pipeline utilizing **LightGBM** to forecast 3-month forward sales for multiple items across various store locations. 

The pipeline achieves a highly competitive **SMAPE score of 12.70%** through rigorous time-series feature engineering and a strict validation setup designed to prevent data leakage.

---

## 🛠️ Feature Engineering & Preventing Data Leakage
Time-series forecasting requires strict engineering to prevent the model from "looking into the future." This pipeline solves this by:

1. **Auto-Path Detection:** Dynamically crawls the local or cloud infrastructure (`os.walk`) to locate datasets without hardcoded paths.
2. **Multi-Week Historical Lags:** Establishes a strict **91-day (13 weeks), 98-day, and 105-day lag window**. This matches the exact forecasting horizon required for the test set.
3. **Rolling Statistics Isolation:** Computes rolling means and standard deviations exclusively on top of the 91-day lagged features, completely eliminating target leakage.
4. **Temporal Categorization:** Extracts calendar-based variations (day of the week, month, year, day of the year, and weekend flags) to capture cyclical shopping habits.

---

## 📈 Model Architecture & Training Execution
* **Algorithm:** LightGBM Regressor (Tree-based Gradient Boosting).
* **Validation Strategy:** Time-based split. The model trains on historical data and validates strictly on the **last 90 days** of the training sequence to simulate real-world production deployment.
* **Hyperparameter Control:** Features structural constraints (`max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`) and utilizes **Early Stopping** (50 rounds) to halt training the moment validation loss plateaus.

---

## 📊 Performance Metrics & Output
Upon executing the pipeline across **815,000 training samples**, the optimization engine achieved the following results:

| Metric | Score |
| :--- | :--- |
| **Mean Absolute Error (MAE)** | 6.01 units |
| **SMAPE Score** | **12.70%** |

*The pipeline automatically evaluates the metrics and exports a clean, evaluation plot (`forecast_evaluation_clean.png`) mapping actual sales against the LightGBM forecast.*

---

## 🚀 Key Implementation Snippet
```python
# Multi-week historical lags generation to align with the 3-month forecast horizon
df["sales_lag_91"] = df.groupby(["store", "item"])["sales"].shift(91)
df["sales_lag_98"] = df.groupby(["store", "item"])["sales"].shift(98)

# Rolling metrics engineered completely out of the lag window to block leakage
df["sales_roll_mean_7"] = df.groupby(["store", "item"])["sales_lag_91"].transform(lambda x: x.rolling(window=7).mean())
