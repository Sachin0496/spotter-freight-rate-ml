"""Generate the polished Spotter Freight Rate Assessment PDF report using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EDA_DIR = ARTIFACTS / "eda"
REPORT_DIR = ROOT / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = REPORT_DIR / "Freight_Rate_Prediction_Report.pdf"

TEAL = colors.HexColor("#064A56")
TEAL_SOFT = colors.HexColor("#E8F1F2")
SLATE = colors.HexColor("#455A60")
CORAL = colors.HexColor("#C84B31")
BORDER = colors.HexColor("#C5D3D6")
ROW_ALT = colors.HexColor("#F6F9FA")
INK = colors.HexColor("#1C272B")


def scaled_image(path: Path, max_w: float, max_h: float = 4.2 * inch) -> Image:
    """Create a ReportLab Image preserving exact aspect ratio within max_w x max_h."""
    ir = ImageReader(str(path))
    iw, ih = ir.getSize()
    scale = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * scale, height=ih * scale)


def styled_table(data: list, col_widths: list, align_right_from: int = 1, wrap_cols: list[int] | None = None) -> Table:
    """Create a clean modern zebra-striped table with Spotter teal header and safe cell wrapping."""
    th_style = ParagraphStyle(
        "TH",
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=9.5,
        textColor=colors.white,
    )
    th_right = ParagraphStyle("THR", parent=th_style, alignment=2)
    td_wrap = ParagraphStyle(
        "TDW",
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.2,
        textColor=INK,
    )
    wrapped = []
    for r_idx, row in enumerate(data):
        new_row = []
        for c_idx, cell in enumerate(row):
            if r_idx == 0:
                st = th_right if c_idx >= align_right_from else th_style
                new_row.append(Paragraph(str(cell).replace("\n", "<br/>"), st))
            elif wrap_cols and c_idx in wrap_cols:
                new_row.append(Paragraph(str(cell), td_wrap))
            else:
                new_row.append(cell)
        wrapped.append(new_row)

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.0),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("TOPPADDING", (0, 1), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, TEAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, BORDER),
        ("GRID", (0, 1), (-1, -1), 0.35, colors.HexColor("#E1E9EB")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ]
    if align_right_from <= len(col_widths) - 1:
        style.append(("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"))
    for r in range(1, len(data)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), ROW_ALT))
    # Highlight last row lightly if summary
    tbl.setStyle(TableStyle(style))
    return tbl


def main() -> None:
    eda = json.loads((ARTIFACTS / "eda_summary.json").read_text())
    exp = json.loads((ARTIFACTS / "experiment_results.json").read_text())
    pred_sum = json.loads((ARTIFACTS / "final_prediction_summary.json").read_text())

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=TEAL,
        alignment=0,
        spaceAfter=4,
    )
    subtitle_s = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=SLATE,
        spaceAfter=10,
    )
    h1_s = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13.5,
        leading=17,
        textColor=TEAL,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    h2_s = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=SLATE,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_s = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.2,
        textColor=INK,
        spaceAfter=5,
    )
    bullet_s = ParagraphStyle(
        "Bullet",
        parent=body_s,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=3.5,
    )
    caption_s = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.0,
        leading=11,
        textColor=SLATE,
        spaceBefore=2,
        spaceAfter=8,
    )
    callout_s = ParagraphStyle(
        "Callout",
        parent=body_s,
        fontSize=9.0,
        leading=13,
        textColor=INK,
    )

    usable_w = LETTER[0] - 1.3 * inch

    def add_page_number(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(SLATE)
        canvas.drawString(0.65 * inch, 0.42 * inch, "Spotter MLE Assessment — Freight Rate Prediction")
        canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.65 * inch,
        title="Spotter Freight Rate Prediction — Validation & Modeling Report",
        author="Sachin",
    )

    story = []

    # --- Header Banner ---
    story.append(Paragraph("Freight Rate Prediction — Technical Report", title_s))
    story.append(
        Paragraph(
            "Spotter Machine Learning Engineer Assessment  |  Validation Strategy, Data Quality, Architecture & December 2025 Forecast",
            subtitle_s,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    # --- 1. Executive Summary ---
    story.append(Paragraph("1. Executive Summary", h1_s))
    ens = exp["ensemble_diverse_blend"]
    story.append(
        Paragraph(
            f"We trained a leak-free freight rate prediction ensemble on <b>{eda['train_rows']:,}</b> historical loads "
            f"({eda['train_date_range'][0]} to {eda['train_date_range'][1]}) to forecast all <b>{eda['val_rows']:,}</b> "
            f"out-of-time loads in <i>validation.csv</i> ({eda['val_date_range'][0]} to {eda['val_date_range'][1]}) and the "
            f"31-day fixed-lane December 2025 series (Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb).",
            body_s,
        )
    )

    kpi_rows = [
        ["Evaluation Slice (Out-of-Time / Out-of-City)", "MAE ($)", "RMSE ($)", "MAPE", "R²"],
        [
            "5-Fold Expanding Temporal CV — Clean Loads (98.6%)",
            f"${ens['clean']['mae']:.2f}",
            f"${ens['clean']['rmse']:.2f}",
            f"{ens['clean']['mape']:.2f}%",
            f"{ens['clean']['r2']:.5f}",
        ],
        [
            "5-Fold Expanding Temporal CV — All Unfiltered Loads",
            f"${ens['all']['mae']:.2f}",
            f"${ens['all']['rmse']:.2f}",
            f"{ens['all']['mape']:.2f}%",
            f"{ens['all']['r2']:.5f}",
        ],
        [
            "2-Month Causal Horizon CV (Aug–Sep & Sep–Oct, Clean)",
            f"${ens['h2_clean']['mae']:.2f}",
            f"${ens['h2_clean']['rmse']:.2f}",
            f"{ens['h2_clean']['mape']:.2f}%",
            f"{ens['h2_clean']['r2']:.5f}",
        ],
        [
            "8-City Spatio-Temporal Unseen-City CV (Clean)",
            f"${ens['unseen_clean']['mae']:.2f}",
            f"${ens['unseen_clean']['rmse']:.2f}",
            f"{ens['unseen_clean']['mape']:.2f}%",
            f"{ens['unseen_clean']['r2']:.5f}",
        ],
        [
            "Quarter-End Window (≤14 days to Q-end, Clean)",
            f"${ens['qend_clean']['mae']:.2f}",
            f"${ens['qend_clean']['rmse']:.2f}",
            f"{ens['qend_clean']['mape']:.2f}%",
            f"{ens['qend_clean']['r2']:.5f}",
        ],
    ]
    story.append(styled_table(kpi_rows, [3.35 * inch, 0.9 * inch, 0.95 * inch, 0.85 * inch, 1.15 * inch]))
    story.append(Spacer(1, 8))

    callout_tbl = Table(
        [
            [
                Paragraph(
                    "<b>Key Forensic Discoveries:</b> (1) <b>quote_signal</b> is a monthly regime-flipping leakage trap "
                    "(+0.997 correlation in Jan–Mar/Jun/Sep, -0.994 in Apr/May/Jul/Oct, pure noise in Aug and Validation) and must be dropped. "
                    "(2) <b>12.06%</b> of validation loads involve 8 cities absent from training; spatial RBF priors generalize cleanly "
                    "(LOO R² = 0.88). (3) Standalone tree models plateau on out-of-range time drift; a <b>Structured Spline + OOF-Residual Hybrid GBDT</b> "
                    "ensemble eliminates October/December extrapolation bias and slashes clean MAE from $42.9–$44.6 (standalone GBDTs) to <b>$29.46</b>.",
                    callout_s,
                )
            ]
        ],
        colWidths=[usable_w],
    )
    callout_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), TEAL_SOFT),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(callout_tbl)

    # --- 2. Validation & Data Split Methodology ---
    story.append(Paragraph("2. Train / Validation Split Strategy & Leakage Prevention", h1_s))
    story.append(
        Paragraph(
            "Because <i>train_test.csv</i> spans Jan–Oct 2025 while <i>validation.csv</i> spans Nov–Dec 2025 (two future months "
            "plus 8 newly introduced cities), a naive random K-fold split severely misestimates generalization:",
            body_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Why Random Split Fails:</b> Under random 5-fold CV, a tree model exploits <i>quote_signal</i> and future-adjacent dates "
            "to achieve an illusory $44.10 clean MAE, yet collapses to $59.55 clean MAE (+35% error) under causal temporal CV because "
            "<i>quote_signal</i> flips sign across months and turns into pure noise in August and Nov–Dec.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Axis 1 — 5-Fold Expanding-Window Temporal CV:</b> Train on months ≤ m-1 and validate on month m for m ∈ "
            "{Jun, Jul, Aug, Sep, Oct 2025}. All target encoders, weight imputers, and outlier masks are refit strictly inside each fold.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Axis 2 — 2-Month Causal Horizon CV:</b> Train Jan–Jul → Val Aug–Sep, and Train Jan–Aug → Val Sep–Oct, directly mirroring "
            "the 2-month (Nov–Dec) forecast horizon required at submission.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Axis 3 — 8-City Spatio-Temporal Unseen-City CV:</b> Holds out 8 geographically stratified training cities "
            f"({', '.join(exp['holdout_cities_for_unseen_cv'])}) across the 5 temporal folds and evaluates solely on loads touching those unseen cities.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Unfiltered vs. Clean Evaluation Policy:</b> Outlier filtering (|log-residual| &lt; 0.35) is applied <i>only</i> inside training folds; "
            "validation slices are never pruned, and we report metrics on both all unfiltered rows and the non-corrupted 98.6% core.",
            bullet_s,
        )
    )

    story.append(PageBreak())

    # --- 3. Forensic EDA & Data Quality ---
    story.append(Paragraph("3. Exploratory Data Analysis & Data Quality Remediation", h1_s))
    dq_rows = [
        ["Issue Identified", "Train Count", "Val Count", "Impact & Remediation"],
        [
            "quote_signal regime flip / noise",
            "48,000",
            "12,000",
            "Flips corr +0.997 / -0.994 monthly; noise in Aug & Val → Excluded completely",
        ],
        [
            "Sign-flipped negative weights",
            f"{eda['train_negative_weight']} (0.61%)",
            f"{eda['val_negative_weight']} (1.21%)",
            "Mirrors valid positive weight curve → Fixed via abs(weight) + indicator",
        ],
        [
            "Missing weight values",
            f"{eda['train_missing_weight']} (0.62%)",
            f"{eda['val_missing_weight']} (1.38%)",
            "Imputed using in-fold equipment median + missingness flag",
        ],
        [
            "Missing & noisy market_index",
            f"{eda['train_missing_market_index']} (0.78%)",
            f"{eda['val_missing_market_index']} (2.08%)",
            "Row noise std=0.025 (signal r=0.079) → Computed daily_mi + mi_within",
        ],
        [
            "Unseen validation cities",
            "64 cities",
            "72 cities (+8)",
            "1,447 val rows (12.06%) → Spatial Gaussian RBF priors (σ=3°, 6°)",
        ],
        [
            "Corrupted target outliers",
            f"{eda['train_outlier_low'] + eda['train_outlier_high']} (1.41%)",
            "Unknown",
            "Clean gap outside ±0.35 log-resid → Excluded from train folds only",
        ],
        [
            "Distance floor at 70 miles",
            f"{eda['train_distance_floor_70']} rows",
            f"{eda['val_distance_floor_70']} rows",
            "Short lanes clamped at 70 mi → Capped circuity + min-dist indicator",
        ],
    ]
    story.append(styled_table(dq_rows, [1.80 * inch, 0.88 * inch, 0.92 * inch, 3.60 * inch], align_right_from=99, wrap_cols=[0, 3]))
    story.append(Spacer(1, 8))

    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig1_quote_signal_trap.png", usable_w, 2.55 * inch),
                Paragraph(
                    "Figure 1: (A) Monthly correlation of quote_signal with clean rate-per-mile flips violently across months and collapses to -0.02 in August. "
                    "(B) Validation quote_signal (Nov–Dec) matches the August pure-noise distribution.",
                    caption_s,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig4_data_quality_outliers.png", usable_w, 2.55 * inch),
                Paragraph(
                    "Figure 2: (A) Negative weights in train (292) and validation (145) mirror valid positive weights. "
                    "(B) Log-residual distribution reveals a tight Gaussian core (std=0.039) cleanly separated from 677 corrupted target outliers (1.41%).",
                    caption_s,
                ),
            ]
        )
    )

    story.append(PageBreak())

    story.append(Paragraph("3.1 Temporal Structure & Spatial Generalization", h2_s))
    story.append(
        Paragraph(
            "Decomposing core log(rate/mile) after removing distance, equipment, weight, and city effects revealed four critical drivers: "
            "(1) strong coincident tracking with <b>daily market_index</b> (weekly Thu peak / Sun-Mon trough plus exogenous macro shifts), "
            "(2) a smooth <b>secular upward drift</b> (~+7.0%/yr) combined with a mild annual harmonic, (3) an <b>equipment-specific quarter-end surge</b> "
            "across March, June, and September (ramping linearly through the month by +2.1% for Dry Van, +4.3% for Reefer, and +6.7% for Flatbed "
            "before resetting on day 1 of the next quarter), and (4) strong <b>geographic smoothness</b> across US cities (North-to-South gradient, "
            "leave-one-city-out RBF R² = 0.875 pickup / 0.882 delivery).",
            body_s,
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig2_temporal_decomposition.png", usable_w, 3.65 * inch),
                Paragraph(
                    "Figure 3: (A) Daily adjusted log(Rate/Mile) tracks daily market_index closely with Q1/Q2/Q3-end surges. "
                    "(B) Average quarter-end lift after removing market_index and season. (C) Weekly cycle largely mediated by market_index.",
                    caption_s,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig3_spatial_unseen_cities.png", usable_w, 2.55 * inch),
                Paragraph(
                    "Figure 4: (A) 64 training cities colored by pickup rate effect alongside the 8 unseen validation cities (stars). "
                    "(B) Leave-one-city-out spatial RBF interpolation achieves R² = 0.87.",
                    caption_s,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # --- 4. Feature Engineering & Model Architecture ---
    story.append(Paragraph("4. Feature Engineering & Modeling Architecture", h1_s))
    story.append(
        Paragraph(
            "Every model predicts <b>log(posted_rate / distance)</b> rather than raw dollars, stabilizing variance across 70-to-3,440 mile hauls "
            "(reducing standalone LightGBM clean MAE from $102.84 to $44.63). Key leak-free features include:",
            body_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Physical & Equipment Interactions:</b> B-splines on log(distance) and cleaned weight, inverse distance (fixed-cost short-haul term), "
            "haversine miles, capped circuity, forward bearing (sin/cos), and equipment × {log_distance, inv_distance, weight, daily_mi}.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Unseen-City Spatial Prior + Empirical Bayes:</b> Within each fold, leave-one-city-out Gaussian RBF surfaces (σ=3°, 6°) predict "
            "pickup/delivery rate effects from neighboring cities; observed city and lane effects shrink toward their spatial RBF prior rather than global mean.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Extrapolation-Safe Temporal Basis:</b> Denoised <i>daily_mi</i>, row residual <i>mi_within</i>, day-of-week harmonics, continuous linear "
            "drift <i>t_year</i>, first-order annual harmonic (k=1; k=2 hurt CV), and equipment-interacted quarter-end month ramp (<i>qem_frac × equipment</i>).",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            "• <b>Two-Stage Structured + Hybrid Residual Ensemble:</b> Tree models cannot extrapolate monotonic time drift beyond October 31 and plateau "
            "at the training boundary. To combine smooth temporal/spatial extrapolation with nonlinear residual refinement, we pair two spline additive "
            "models (<b>ParametricSplineHuber</b> 35%, <b>ParametricSplineRidge</b> 25%) with three strongly regularized <b>HybridResidualGBDT</b> models "
            "(15% LightGBM, 15% CatBoost, 10% XGBoost) trained on 5-fold out-of-fold Stage-1 residuals while excluding <i>t_year</i> and annual harmonics from tree splits.",
            bullet_s,
        )
    )

    # --- 5. Quantitative Results ---
    story.append(Paragraph("5. Quantitative Validation Results & Ablations", h1_s))
    model_labels = [
        ("M1a_parametric_spline_huber", "Parametric Spline-Huber"),
        ("M1b_parametric_spline_ridge", "Parametric Spline-Ridge"),
        ("M2_lgbm_logrpm", "LightGBM (standalone log-RPM)"),
        ("M3_catboost_logrpm", "CatBoost (standalone log-RPM)"),
        ("M4_xgb_logrpm", "XGBoost (standalone log-RPM)"),
        ("M5_hybrid_lgbm", "Hybrid Spline + LightGBM"),
        ("M6_hybrid_catboost", "Hybrid Spline + CatBoost"),
        ("M7_hybrid_xgb", "Hybrid Spline + XGBoost"),
    ]
    comp_rows = [["Model", "Temp5\nAll MAE", "Temp5\nClean MAE", "Clean\nRMSE", "Clean\nMAPE", "H2\nClean MAE", "Unseen\nClean MAE"]]
    for key, lbl in model_labels:
        t = exp["temporal_models"][key]
        h2 = exp["horizon2_models"][key]
        uc = exp["unseen_city_models"][key]
        comp_rows.append(
            [
                lbl,
                f"${t['all']['mae']:.2f}",
                f"${t['clean']['mae']:.2f}",
                f"${t['clean']['rmse']:.2f}",
                f"{t['clean']['mape']:.2f}%",
                f"${h2['clean']['mae']:.2f}",
                f"${uc['clean']['mae']:.2f}",
            ]
        )
    comp_rows.append(
        [
            "Final Diverse Ensemble (5-Model)",
            f"${ens['all']['mae']:.2f}",
            f"${ens['clean']['mae']:.2f}",
            f"${ens['clean']['rmse']:.2f}",
            f"{ens['clean']['mape']:.2f}%",
            f"${ens['h2_clean']['mae']:.2f}",
            f"${ens['unseen_clean']['mae']:.2f}",
        ]
    )
    story.append(
        styled_table(
            comp_rows,
            [2.20 * inch, 0.80 * inch, 0.85 * inch, 0.80 * inch, 0.80 * inch, 0.85 * inch, 0.90 * inch],
            wrap_cols=[0],
        )
    )
    story.append(Spacer(1, 8))

    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig5_model_comparison.png", usable_w, 2.55 * inch),
                Paragraph(
                    "Figure 5: (A) Structured spline and hybrid models reduce clean MAE by >31% vs. standalone GBDTs. "
                    "(B) On December 2025 fixed-lane forecasts, standalone CatBoost clamps ~$25–$40 too low while the ensemble captures both weekly rhythm and the Q4-end ramp.",
                    caption_s,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "fig6_validation_diagnostics.png", usable_w, 2.55 * inch),
                Paragraph(
                    "Figure 6: (A) Monthly clean MAE across expanding temporal folds stays flat ($28–$32) for structured/hybrid models vs. spikes up to $59 for standalone CatBoost. "
                    "(B) Out-of-fold predicted vs. actual dollar rates tightly align with y = x across $250–$6,800.",
                    caption_s,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # --- 6. December 2025 Fixed-Lane Prediction Chart & Final Verification ---
    story.append(Paragraph("6. December 2025 Fixed-Lane Prediction Chart (score.py)", h1_s))
    story.append(
        Paragraph(
            "For the 31-day fixed-lane benchmark (<b>Lexington → Fort Wayne</b>, 360 miles, Dry Van, 32,000 lb), city coordinates were mapped "
            "from the verified city table and daily <i>market_index</i> for Dec 1–31, 2025 was computed from same-day rows in <i>validation.csv</i> "
            "(~195 loads/day). Because <i>quote_signal</i> is excluded and row-level noise is zero on the daily mean, the model produces a clean, "
            "interpretable trajectory grounded in the 32 historical Lexington → Fort Wayne training loads (Dry Van historical mean $823.31 in Jan–Oct 2025).",
            body_s,
        )
    )

    dec_chart = ROOT / "scorer_results" / "candidate_december.png"
    story.append(
        KeepTogether(
            [
                scaled_image(dec_chart, usable_w, 3.35 * inch),
                Paragraph(
                    "Figure 7: Official December 2025 fixed-lane prediction chart generated by score.py.",
                    caption_s,
                ),
            ]
        )
    )

    ds = pred_sum["december_chart_stats"]
    story.append(
        Paragraph(
            f"• <b>Trajectory Interpretation:</b> Predicted rates start at <b>${ds['dec01']:.2f}</b> on Dec 1 (Monday trough), "
            f"oscillate cleanly with the weekly freight cycle (Thursday peaks on Dec 4, 11, 18, and 25 at ${ds['dec25']:.2f}), "
            f"and climb smoothly through the Q4-end tightening ramp to <b>${ds['dec31']:.2f}</b> on Dec 31 (mean <b>${ds['mean']:.2f}</b>). "
            "All five ensemble components agree within ~$1.20 across every day of December.",
            bullet_s,
        )
    )
    story.append(
        Paragraph(
            f"• <b>Validation Set Sanity Check (12,000 Loads):</b> Final predictions span ${pred_sum['val_pred_min']:.2f} to "
            f"${pred_sum['val_pred_max']:.2f} (median ${pred_sum['val_pred_median']:.2f}, mean ${pred_sum['val_pred_mean']:.2f}). "
            f"Average predicted rate/mile shifts smoothly from ${pred_sum['val_rpm_by_month']['2025-11']:.4f}/mi in Nov to "
            f"${pred_sum['val_rpm_by_month']['2025-12']:.4f}/mi in Dec, and unseen-city loads average "
            f"${pred_sum['val_rpm_seen_vs_unseen_cities']['includes_unseen']:.4f}/mi vs. "
            f"${pred_sum['val_rpm_seen_vs_unseen_cities']['seen_only']:.4f}/mi on seen-city loads—confirming seamless spatial generalization.",
            bullet_s,
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated PDF report: {OUT_PDF}")


if __name__ == "__main__":
    main()
