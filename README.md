# Spotter Freight Rate Prediction — ML Assessment

A leak-free, temporally validated freight rate prediction pipeline for US truckload shipments (`Dry Van`, `Reefer`, `Flatbed`), built for the Spotter Machine Learning Engineer Assessment.

## Key Forensic Findings & Methodology

1. **Eliminating the `quote_signal` Leakage Trap**:
   - In `train_test.csv` (Jan–Oct 2025), `quote_signal` flips sign violently across months (`r = +0.996` in Jan–Mar/Jun/Sep vs `r = -0.994` in Apr/May/Jul/Oct on clean loads) and collapses to pure noise in August (`r = -0.020`).
   - In `validation.csv` (Nov–Dec 2025), `quote_signal` matches August's pure-noise distribution (`mean ≈ 2.05, std ≈ 0.22`).
   - Including `quote_signal` under a naive 5-fold random CV produces an illusory `$44.10` clean MAE that collapses to `$59.55` under causal temporal CV. It is completely excluded from production models.

2. **Data Quality Remediation (Train & Validation)**:
   - **Sign-flipped negative weights**: 292 train rows (`0.61%`) and 145 validation rows (`1.21%`) mirror positive weights with inverted signs; corrected via `abs(weight)` + missing/negative flags.
   - **Missing weights**: 300 train rows (`0.62%`) and 165 validation rows (`1.38%`) imputed via in-fold equipment medians.
   - **Missing & noisy `market_index`**: Imputed via same-day `daily_mi` while retaining `mi_within = mi_clean - daily_mi` (verified signal `r = 0.079`).
   - **Corrupted target outliers**: 677 training rows (`1.41%`) sit cleanly separated outside `±0.35` log-residual (`std = 0.039` core); excluded **only** inside training folds while evaluating CV on both unfiltered and clean validation slices.
   - **Distance floor at 70 miles**: Handled via capped circuity and `is_min_dist_floor`.

3. **Generalizing to 8 Unseen Validation Cities (12.06% of Validation Rows)**:
   - `validation.csv` introduces 8 cities absent from `train_test.csv` (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`).
   - Leave-one-city-out Gaussian RBF spatial priors (`σ = 3°, 6°`, `LOO R² = 0.875–0.882`) plus Empirical-Bayes city/lane shrinkage allow seamless zero-shot generalization.

4. **Extrapolation-Safe Two-Stage Ensemble**:
   - Tree models plateau when extrapolating monotonic time drift (`+7.0%/yr`) and annual harmonics beyond October 31.
   - We predict `log(posted_rate / distance)` with a 5-component ensemble combining smooth additive spline models (**ParametricSplineHuber** 35%, **ParametricSplineRidge** 25%) and strongly regularized **HybridResidualGBDT** models trained on 5-fold OOF Stage-1 residuals (**LightGBM** 15%, **CatBoost** 15%, **XGBoost** 10%) with drift/harmonic columns excluded from tree splits.

## Validation Summary

| Evaluation Suite | MAE ($) | RMSE ($) | MAPE | R² |
| :--- | ---: | ---: | ---: | ---: |
| 5-Fold Expanding Temporal CV — Clean Loads (98.6%) | $29.46 | $42.67 | 1.25% | 0.99903 |
| 5-Fold Expanding Temporal CV — All Unfiltered Loads | $85.33 | $638.30 | 3.58% | 0.82574 |
| 2-Month Causal Horizon CV (Aug–Sep & Sep–Oct, Clean) | $28.71 | $41.70 | 1.23% | 0.99907 |
| 8-City Spatio-Temporal Unseen-City CV (Clean) | $35.43 | $50.76 | 1.53% | 0.99871 |
| Quarter-End Window (`≤14` days to Q-end, Clean) | $31.73 | $45.89 | 1.31% | 0.99893 |

## Repository Structure

```text
├── data/
│   ├── train_test.csv                      # 48,000 labeled development loads (Jan–Oct 2025)
│   ├── validation.csv                      # 12,000 test loads (Nov–Dec 2025)
│   ├── validation_predictions_template.csv
│   ├── december_chart_inputs_raw.csv       # Unfilled template copy for idempotent reruns
│   └── december_chart_inputs.csv           # Filled 31-day December 2025 fixed-lane predictions
├── src/
│   ├── eda.py                              # Forensic EDA & plots (artifacts/eda/)
│   ├── data.py                             # Data loading, cleaning, coordinate & daily MI enrichment
│   ├── features.py                         # Leak-free fit/transform feature & spatial RBF pipeline
│   ├── validation.py                       # Temporal, 2-month horizon, and unseen-city CV splits
│   ├── models.py                           # Spline-Huber, Spline-Ridge, GBDTs & Hybrid OOF-residual models
│   ├── experiments.py                      # Ablations, 8-model CV ladder, and ensemble evaluation
│   ├── train_predict.py                    # Full training & prediction generation
│   └── generate_report.py                  # ReportLab PDF report generator
├── report/
│   └── Freight_Rate_Prediction_Report.pdf  # Final technical report with validation & Dec chart
├── scorer_results/
│   └── candidate_december.png              # Generated & verified by score.py
├── validation_predictions.csv              # Final 12,000 validation predictions
├── score.py                                # Spotter validation & December chart script
├── requirements.txt
└── README.md
```

## Quickstart & Reproduction

```bash
# 1. Create virtual environment (Python 3.12 recommended) and install dependencies
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 2. (Optional) Re-run forensic EDA and cross-validation experiment suite
python -m src.eda
python -m src.experiments

# 3. Train final ensemble on full development set & generate predictions
python -m src.train_predict

# 4. Validate outputs and generate scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 5. (Optional) Regenerate PDF report
python -m src.generate_report
```

The prediction script checks the validation and template IDs and orders the December inputs by date before fitting. It applies the supplied scorer's checks to both rounded outputs before replacing either CSV.

To test export and date alignment without retraining, run `python -m unittest discover -s tests -v`. These tests replay the saved rates in a temporary directory.
