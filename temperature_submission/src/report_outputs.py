"""
Final report, temperature: Figure 1 and the collection step.

figure1_heatmap(merged)  Figure 1 (Section 5.1): mean |range error| by month and lead time.
                         Same chart as in the EDA notebook (PM2), saved to output/eda/figures/.
collect(rel, val)        Copies the four report figures to figures/ and the tables behind the
                         report to results/, named after the report figure or table.

Run from the notebook (last section). Every file it copies is written earlier in the same run.
"""

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import weather_eval as we

ROOT = we.ROOT_DIR
OUT = we.OUTPUT_DIR
FIG_DIR, RES_DIR = ROOT / "figures", ROOT / "results"

# report figure -> file written by the analysis steps
FIGURES = {
    "Figure_1_error_by_month_and_lead.png": OUT / "eda" / "figures" / "09_validity_error_month_lead_heatmap.png",
    "Figure_2_error_vs_simple_forecasts.png": OUT / "pm4" / "figures" / "PM4_A_trustworthy.png",
    "Figure_3_problem_days.png": OUT / "pm3" / "figures" / "PM3_1_problem_days.png",
    "Figure_4_fair_test_2025.png": OUT / "pm4" / "figures" / "PM4_2_fair_test_corrected_models.png",
}

# report table -> file written by the analysis steps (Tables 9 and 10 come from the notebook)
TABLES = {
    "Table_12_factor_verdicts.csv": OUT / "pm3" / "task1b_acceptance.csv",
    "Table_12_group_tests.csv": OUT / "pm3" / "task1b_group_tests.csv",
    "Table_12_regression_and_big_miss.csv": OUT / "pm3" / "task1b_regression_effects.csv",
    "Table_12_random_forest_importance.csv": OUT / "pm3" / "task1b_rf_importance.csv",
    "Table_12_same_direction_every_year.csv": OUT / "pm3" / "task1b_per_year.csv",
    "Section_7.1.4_explained_step_by_step.csv": OUT / "pm3" / "task1b_r2_build_up.csv",
    "Table_13_model_comparison.csv": OUT / "final" / "E1_E2_model_comparison.csv",
    "Table_15_task2_accuracy_by_lead.csv": OUT / "task2" / "task2_temp_accuracy_by_lead.csv",
    "Table_15_task2_head_to_head.csv": OUT / "task2" / "task2_temp_head_to_head.csv",
    "Table_16_fair_test_2025.csv": OUT / "pm4" / "pm4_corrected_models_2025.csv",
}


def figure1_heatmap(merged: pd.DataFrame) -> Path:
    """Figure 1: mean absolute range error (deg C) by target month and lead time."""
    with plt.rc_context({"figure.dpi": 110, "savefig.dpi": 130, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        piv = (merged.assign(month=merged.target_date.dt.month)
               .groupby(["month", "lead_time_days"])["abs_error_range"].mean().unstack())
        fig, ax = plt.subplots(figsize=(9, 4.5))
        im = ax.imshow(piv.values, aspect="auto", cmap="magma_r", origin="lower")
        ax.set(xticks=range(len(piv.columns)), xticklabels=piv.columns,
               yticks=range(len(piv.index)), yticklabels=piv.index,
               xlabel="lead time (days)", ylabel="month",
               title="Mean |range error| (°C) by month and lead time")
        fig.colorbar(im, ax=ax, label="MAE (°C)")
        out = OUT / "eda" / "figures" / "09_validity_error_month_lead_heatmap.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    print("saved", out.relative_to(ROOT))
    return out


def collect(rel: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Copy report figures to figures/ and report tables to results/; return what was copied."""
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    rel.round(4).to_csv(RES_DIR / "Table_9_reliability_by_lead.csv", index=False)
    val.round(4).to_csv(RES_DIR / "Table_10_accuracy_by_lead.csv", index=False)
    rows = [("results/Table_9_reliability_by_lead.csv", "notebook, section 2"),
            ("results/Table_10_accuracy_by_lead.csv", "notebook, section 3")]
    for dest_dir, mapping in [(FIG_DIR, FIGURES), (RES_DIR, TABLES)]:
        for name, src in mapping.items():
            shutil.copyfile(src, dest_dir / name)
            rows.append((f"{dest_dir.name}/{name}", str(src.relative_to(ROOT))))
    return pd.DataFrame(rows, columns=["copied to", "from"])
