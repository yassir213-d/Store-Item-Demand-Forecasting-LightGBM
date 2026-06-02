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

### 🖥️ Execution Logs:
```text
🔍 1. Auto-Detecting Data Paths inside Kaggle Cloud...
✅ Found Train Data at: ../input/competitions/demand-forecasting-kernels-only/train.csv
✅ Found Test Data at: ../input/competitions/demand-forecasting-kernels-only/test.csv
🛠️ 2. Engineering Time-Series Features (Lags & Rolling Windows)...
📈 3. Training Advanced LightGBM Model on 815,000 samples...
[LightGBM] [Info] Auto-choosing col-wise multi-threading, the overhead of testing was 0.055758 seconds.
[LightGBM] [Info] Total Bins 1440
[LightGBM] [Info] Number of data points in the train set: 815000, number of used features: 13

========================================
🎯 MODEL PERFORMANCE METRICS
========================================
• Mean Absolute Error (MAE): 6.01 units
• SMAPE Score              : 12.70%
========================================

📊 5. Generating Clean Visual Evaluation Plot...

<img width="1388" height="590" alt="__results___0_1" src="https://github.com/user-attachments/assets/755ea124-a0cf-42c4-b048-bdf6d0177bae" />
