[開啟 HW2 多元線性回歸網站（GitHub Pages）](https://a0966411725-png.github.io/HW2-Multiple-Linear-regression/)｜[Streamlit Cloud 版](https://hw2-mlr-yenkai.streamlit.app/)

GitHub Pages 版用 stlite 讓同一份 `app.py` 直接在瀏覽器裡執行，沒有伺服器，所以不會休眠或當機。第一次打開要下載 Python，大約 30 秒到 1 分鐘，之後會快很多。

![King County 房價估算網站](website.png)

[GitHub 原始碼](https://github.com/A0966411725-png/HW2-Multiple-Linear-regression)

## 網站功能
- **下拉選單切換 Problem**（加分 1）：① King County 房價（本作業主模型 M4）、② 50 Startups 利潤、③ 自行輸入資料集。
- **Problem ① 五個分頁**：🏠 估價（預測價、95% PI/CI、逐項解釋）｜📊 資料探索（價格分佈、任選特徵散佈圖、相關係數熱圖）｜🧪 特徵選擇（各方法比較、五種方法 × k、Forward 路徑）｜📈 模型評估（10 個模型比較、五大假設、離群值與影響點、預測區間校準、殘差地圖、overfit 曲線）｜📄 報告與 AI 輔助（CRISP-DM 總結、NotebookLM 摘要、報告與對話 PDF 下載）。
- **任意輸入 Dataset**（加分 2）：貼上 CSV 網址（例如 [50_Startups.csv](https://raw.githubusercontent.com/Avik-Jain/100-Days-Of-ML-Code/master/datasets/50_Startups.csv)）或上傳檔案，選擇目標欄位後自動完成 CRISP-DM：資料理解（相關係數）→ 缺值處理與 one-hot 編碼 → 特徵選擇（SelectKBest / RFE / Sequential FS / Lasso / permutation importance，只用訓練資料，並自動比較所有方法）→ 多元線性回歸 → MAE、MSE、RMSE、R²、Adjusted R² → 含 95% 預測區間的預測圖、殘差圖、五大假設檢查 → 預測新樣本、下載預測結果 CSV。
- 兩個網址：GitHub Pages 版（`index.html`，stlite）沒有伺服器，不會休眠；Streamlit Cloud 版由 GitHub Actions 每 2 小時用瀏覽器造訪一次（`.github/workflows/keep-awake.yml`），避免 12 小時沒人造訪就休眠。
- 直接連結：[① 房價](https://a0966411725-png.github.io/HW2-Multiple-Linear-regression/?problem=1)｜[② 50 Startups](https://a0966411725-png.github.io/HW2-Multiple-Linear-regression/?problem=2)｜[③ 自行輸入](https://a0966411725-png.github.io/HW2-Multiple-Linear-regression/?problem=3)

| 📊 資料探索 | 🧪 特徵選擇 |
|---|---|
| ![](screenshots/1_eda.png) | ![](screenshots/1_feature_selection.png) |
| **📈 模型評估** | **📄 報告與 AI 輔助** |
| ![](screenshots/1_evaluation.png) | ![](screenshots/1_report.png) |
| **② 50 Startups 利潤** | **③ 自行輸入資料集** |
| ![](screenshots/2_startups.png) | ![](screenshots/3_custom_dataset.png) |

# HW2 — King County House Price Prediction (Multiple Linear Regression, CRISP-DM)

學號 7115064191 ｜ 延伸自 [HW1-CWA-Weather](https://github.com/A0966411725-png/HW1-CWA-Weather)

**Dataset**: [House Sales in King County, USA (Kaggle)](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) — 21,613 sales (2014/05–2015/05), 18 features, target `price`.

## Run
```bash
pip install -r requirements.txt
python 7115064191_hw2.py      # full CRISP-DM pipeline → figures/, results/, model/  (Mac: python3, 1–2 min)
python predict.py --sqft_living 2000 --grade 8 --zipcode 98052 --lat 47.68
python predict.py --explain    # why the model predicts this price
streamlit run app.py           # the website (online: https://a0966411725-png.github.io/HW2-Multiple-Linear-regression/)
```
Run on macOS and Windows with identical results (latest version, with Optuna, verified on Windows). On Windows with Smart App Control, the newest pandas / scikit-learn DLLs may be blocked; use a venv with `pandas==2.2.3 scikit-learn==1.5.2`.

## CRISP-DM
| Phase | What was done |
|---|---|
| Business Understanding | Estimate a fair sale price **with a 95% prediction interval**; success criteria R² ≥ 0.75, MAPE ≤ 20%, PI coverage 93–97% |
| Data Understanding | 18 features, no missing values, price right-skewed (skew 4.02 → 0.43 after log), collinear area columns |
| Data Preparation | Drop duplicate/invalid rows (21,613 → 21,419), `log(price)`, `house_age`, `is_renovated`, `has_basement`, log areas, zipcode one-hot; 80/20 split |
| Modeling | Feature selection: correlation, VIF, backward elimination (p<0.05), RFECV, LassoCV, plus forward stepwise and exhaustive best-subset search (131,071 subsets) as cross-checks; every method compared on the test set, plus the assignment page's SelectKBest / RFE / Sequential FS / Lasso / permutation importance at k = 5, 8, 12, 14 (training data only) → **12 features**; models M1–M5 (M5 = degree-2 polynomial), Ridge, Lasso, **Optuna-tuned Elastic Net**, RF/HGB benchmarks; supplementary AR(3) on weekly median price |
| Evaluation | MSE, RMSE, MAE, MAPE, R², Adj R², 5-fold CV; training/test curves and learning curves (overfit/underfit); the five MLR assumptions (Breusch-Pagan, Jarque-Bera, Durbin-Watson, VIF, HC3 robust SE); outliers & influential points (Cook's distance, leverage, studentized residuals, sensitivity refit); PI calibration at 50–99%; residual map; success-criteria check |
| Deployment | `model/house_price_mlr.pkl.gz` (pickle + gzip) + `predict.py` (price + 95% CI/PI; `--explain` breaks the prediction down feature by feature) + Streamlit website `app.py` |

## Results (test set, 4,284 houses)
| Model | #feat | R² (log) | CV R² | RMSE ($) | MAPE | 95% PI coverage |
|---|---|---|---|---|---|---|
| M1 Simple LR (log sqft_living) | 1 | 0.453 | 0.455 | 296,181 | 33.1% | – |
| M2 MLR all | 17 | 0.775 | 0.772 | 187,262 | 19.8% | – |
| **M3 MLR selected** | 12 | 0.761 | 0.761 | 195,199 | 20.3% | 94.4% |
| **M4 M3 + zipcode one-hot** | 12+69 | **0.878** | 0.879 | 142,491 | 13.7% | 94.0% |
| Lasso (M4 design) | 12+69 | 0.877 | 0.878 | 143,021 | 13.8% | – |
| Elastic Net (Optuna, M4 design) | 12+69 | 0.878 | 0.879 | 142,493 | 13.7% | – |
| M5 Polynomial deg-2 + zipcode | 87+69 | 0.887 | 0.889 | 134,921 | 13.1% | – |
| Random Forest (benchmark) | 18 | 0.892 | 0.889 | 144,842 | 12.3% | – |
| HistGradientBoosting (benchmark) | 18 | 0.905 | 0.903 | 137,215 | 11.6% | – |

Selected features: `bedrooms, log_sqft_living, log_sqft_lot, floors, waterfront, view, condition, grade, has_basement, house_age, is_renovated, lat`

Public solutions summarised with NotebookLM report R² ≈ 0.65–0.70 for multiple linear regression and ≈ 0.85–0.87 for tree ensembles; M4 (still a linear model) reaches 0.878 and adds a well-calibrated prediction interval.

![prediction interval](figures/07_mlr_zip_prediction_interval.png)
![PI calibration](figures/13_pi_calibration.png)
![residual map](figures/14_residual_map.png)
![feature-selection methods](figures/16_selection_methods.png)
![selection methods x k](figures/19_selection_k_sweep.png)
![training vs test curves](figures/17_train_test_curves.png)
![model comparison](figures/10_model_comparison.png)

## Files
- `7115064191_hw2.py` — main program (also writes `results/run_log.txt`)
- `predict.py` — deployment demo (predict + explain new houses)
- `app.py` + `generic_mlr.py` — Streamlit website (problem dropdown, any-dataset regression); `index.html` runs the same app in the browser for GitHub Pages (stlite); `website.png`, `website_problem2.png`, `screenshots/` — screenshots (regenerate with `.github/scripts/take_screenshots.py`); `data/50_Startups.csv` — offline copy of problem 2 data
- `7115064191_hw2_report.pdf` / `report.html` — report (CRISP-DM, AI 輔助內容 (Claude Code), NotebookLM 摘要, 主流解法比較)
- `7115064191_ai_conversation.pdf` / `ai_conversation.html` — AI 輔助內容 (Claude Code conversation log)
- `figures/` (20 charts), `results/` (metrics, feature selection, selection-method comparison, methods × k sweep, feature rankings, best subset, Optuna trials, diagnostics, influence analysis, PI calibration, AR), `model/` — generated outputs
