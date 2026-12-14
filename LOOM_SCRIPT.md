# 2.5-Minute Loom Walkthrough Script

**Setup on screen before pressing record**: Have tabs ready for (1) `report/Freight_Rate_Prediction_Report.pdf` (Figures 1–4 & 7), (2) `src/features.py`, `src/validation.py`, `src/models.py`, and (3) terminal showing `score.py` passing. Keep camera on!

---

### [0:00 – 0:30] Key EDA Findings (Show Report Page 2 & 3 — `fig1` & `fig2`)
> "Hi Ena and Spotter team—I'm Sachin, and here's a quick walkthrough of my freight rate prediction solution.
>
> The biggest discovery from exploratory analysis was **`quote_signal`**: in `train_test.csv`, its correlation with clean rate-per-mile flips from **`+0.996`** in Jan–Mar, Jun, and Sep to **`-0.994`** in Apr, May, Jul, and Oct—and collapses to **`-0.02`** pure noise in August. Checking `validation.csv` for Nov–Dec, `quote_signal` matches August's pure-noise distribution (`std=0.22`). So any model relying on `quote_signal` fails in production, and I excluded it completely.
>
> Second, decomposing daily residuals revealed a clear **weekly cycle** tracked by `market_index`, an upward **secular drift** of ~7% per year, and an **equipment-specific quarter-end surge** across March, June, and September—ramping +2.1% for Dry Van, +4.3% for Reefer, and +6.7% for Flatbed before dropping back on day 1 of the next quarter."

### [0:30 – 1:00] Data-Quality Issues & Fixes (Show Page 2 Data-Quality Table & `fig4`)
> "On data quality, I identified and fixed five issues:
> 1. **Negative weights**: 292 training rows and 145 validation rows had sign-flipped negative weights (`-47,500` to `-5,000` lb) mirroring valid loads—fixed with `abs(weight)` plus a flag.
> 2. **Missing weights** (~0.6% train, ~1.4% val): imputed with in-fold equipment medians.
> 3. **Missing and noisy `market_index`**: within-day `market_index` has `0.025` noise alongside real signal (`r=0.079`), so I computed `daily_mi` to denoise and impute missing values while retaining `mi_within`.
> 4. **Target outliers**: 677 training rows (`1.41%`) sit completely isolated outside `±0.35` log-residual (`std=0.039` core). I filter these **only inside training folds**, never on validation folds.
> 5. **8 unseen cities in validation** (`12.06%` of validation rows): I built leave-one-city-out Gaussian RBF spatial priors (`LOO R² = 0.88`) so unseen cities smoothly inherit nearby rate levels."

### [1:00 – 1:35] Validation & Data Split Strategy (Show Page 1 & `src/validation.py`)
> "Because `train_test.csv` covers Jan–Oct and `validation.csv` tests two future months plus 8 unseen cities, a random K-fold split is misleading—on our ablation, random CV with `quote_signal` scored `$44.10` clean MAE but jumped to `$59.55` under causal temporal splits.
>
> So I built a three-axis leak-free CV suite where all encoders, imputers, and outlier masks fit strictly inside each training fold:
> - **5-fold expanding temporal CV** predicting Jun, Jul, Aug, Sep, and Oct from prior months;
> - **2-month causal horizon CV** (Aug–Sep and Sep–Oct), matching the Nov–Dec forecast horizon;
> - **8-city spatio-temporal CV**, holding out 8 geographically stratified cities from training to test unseen-city generalization."

### [1:35 – 2:10] Model Reasoning & Code Walkthrough (Show `src/features.py`, `src/models.py`, & Page 5 `fig5`/`fig6`)
> "In `src/models.py`, I predict `log(posted_rate / distance)` to stabilize variance across haul lengths, which alone cuts LightGBM clean MAE from `$102.84` to `$44.63`.
>
> More importantly, standalone tree models cannot extrapolate linear time drift beyond October—on December's fixed lane, standalone CatBoost clamps ~$30 too low. So my final solution is a **5-model structured spline + hybrid OOF-residual ensemble**: 35% Spline-Huber, 25% Spline-Ridge, and 40% strongly regularized LightGBM/CatBoost/XGBoost trained on 5-fold out-of-fold Stage-1 residuals while excluding drift and harmonics from tree splits.
>
> On 5-fold temporal CV, this reduces clean MAE to **`$29.46`** (`1.25%` MAPE, `$85.33` unfiltered MAE), **`$28.71`** on the 2-month horizon, and **`$35.43`** on unseen cities."

### [2:10 – 2:35] December Chart & Closing (Show `scorer_results/candidate_december.png` & `score.py`)
> "Running `src/train_predict.py` and `score.py` validates all 12,000 predictions and produces `candidate_december.png` for Lexington to Fort Wayne (360 mi Dry Van). It starts at `$842.68` on Dec 1, cleanly follows the weekly Thu-peak/Sun-trough cycle, and ramps smoothly through the Q4-end surge to `$888.74` on Dec 31. Thanks for watching!"
