"""Run every wind script used in the final report, in order, from a fresh unzip.

Usage (from this folder):
    python run_wind.py            # full run, about 5 minutes
    python run_wind.py --from 3   # restart from step 3 if an earlier run stopped
    python run_wind.py --only 2   # run a single step

Each step runs in the folder its script expects, and its printout is saved to
logs/<step>.log. The run stops at the first failing step.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T1, T2 = ROOT / "task 1", ROOT / "task2"

# (step name, folder to run in, scripts in order)
STEPS = [
    ("1_task1_pipeline", T1, ["run_all.py"]),  # parse bulletins, merge, reliability/validity, verify_numbers.py
    ("2_eda_13_stations", T1 / "eda_pm2", ["eda_pm2.py", "season_flip_check.py", "h1_calibration_test.py",
                                           "h4_typhoon_test.py", "verify_eda_pm2.py"]),
    ("3_baselines_factors", T1 / "pm3", ["p1_baselines.py", "p2_diagnostics.py", "p3_prepare.py", "g5_checks.py"]),
    ("4_task2_benchmark", T2 / "wind_benchmark", ["t2_build.py", "t2_calibrate.py", "t2_metrics.py", "t2_aligned.py",
                                                  "t2_factor_alignment.py", "verify_t2.py"]),
    ("5_task2_patterns", T2 / "pm4_v6", ["pm4_v6_wind.py"]),
    ("6_final_report", T1 / "final_report", ["fr_tables.py", "fr_factor_checks.py", "fr_models.py", "fr_figures.py",
                                                   "fr_extra_numbers.py"]),
]

# Step 7: copy the report figures and the tables behind the report into results/ and figures/
COLLECT = {
    "figures": {
        "W1_band_vs_station_wind.png": T1 / "final_report/figures/W1_band_vs_station_wind.png",
        "W2_reliability.png": T1 / "final_report/figures/W2_reliability.png",
        "W3_validity.png": T1 / "final_report/figures/W3_validity.png",
        "W4_factors.png": T1 / "final_report/figures/W4_factors.png",
        "W5_benchmark.png": T1 / "final_report/figures/W5_benchmark.png",
    },
    "results": {
        "reliability_by_lead.csv": T1 / "reliability/reliability_by_lead.csv",
        "revisions_by_step.csv": T1 / "final_report/tables/t_revisions.csv",
        "hit_rate_by_station.csv": T1 / "eda_pm2/tables/t1_station_summary.csv",
        "monthly_band_vs_station_wind.csv": T1 / "eda_pm2/tables/t14_monthly_band_vs_station_wind.csv",
        "offshore_caveat_exposed_stations.csv": T1 / "eda_pm2/tables/t9_offshore_caveat_exposed_stations.csv",
        "typhoon_big_miss_share.csv": T1 / "eda_pm2/tables/t20_h4_big_miss_share.csv",
        "station_correction_by_station.csv": T1 / "pm3/tables/p1_station_summary.csv",
        "station_correction_key_numbers.json": T1 / "eda_pm2/h1_key_numbers.json",
        "W2_accuracy_by_lead.csv": T1 / "final_report/tables/t_validity_by_lead.csv",
        "W4_factor_checks.csv": T1 / "final_report/tables/t_factor_checks_spring_marapr.csv",
        "factor_checks_with_typhoon_and_monsoon.csv": T1 / "pm3/tables/g5_checks.csv",
        "numbers_quoted_in_text.json": T1 / "final_report/tables/t_extra_numbers.json",
        "W5_model_comparison.csv": T1 / "final_report/tables/t_model_comparison.csv",
        "W6_W8_task2_key_numbers.json": T2 / "wind_benchmark/t2_key_numbers.json",
        "task2_by_lead.csv": T2 / "wind_benchmark/tables/t2_3_by_lead.csv",
        "task2_by_exposure.csv": T2 / "wind_benchmark/tables/t2_2_by_exposure.csv",
        "task2_station_scores.csv": T2 / "wind_benchmark/tables/t2_1_station_scores.csv",
        "task2_factors_by_source.csv": T2 / "wind_benchmark/tables/t2_8_factor_alignment.csv",
        "W7_task2_by_season_month_year.csv": T2 / "pm4_v6/tables/t2_wind_patterns_by_time.csv",
    },
}


def collect():
    print(f"[7/7] 7_collect_results", flush=True)
    for sub, files in COLLECT.items():
        (ROOT / sub).mkdir(exist_ok=True)
        for new, src in files.items():
            shutil.copy(src, ROOT / sub / new)
    print(f"      copied {len(COLLECT['figures'])} figures to figures/ and {len(COLLECT['results'])} tables to results/")


start, only = 1, None
if "--from" in sys.argv:
    start = int(sys.argv[sys.argv.index("--from") + 1])
if "--only" in sys.argv:
    only = int(sys.argv[sys.argv.index("--only") + 1])

(ROOT / "logs").mkdir(exist_ok=True)
t_all = time.time()
for i, (name, folder, scripts) in enumerate(STEPS, 1):
    if i < start or (only is not None and i != only):
        continue
    for d in ("tables", "figures"):
        (folder / d).mkdir(exist_ok=True)
    log = ROOT / "logs" / f"{name}.log"
    text = ""
    print(f"[{i}/{len(STEPS) + 1}] {name}", flush=True)
    for s in scripts:
        t0 = time.time()
        res = subprocess.run([sys.executable, s], cwd=folder, capture_output=True, text=True)
        out = res.stdout + (("\n[stderr]\n" + res.stderr) if res.stderr.strip() else "")
        out = out.replace(str(ROOT) + "/", "")  # keep the logs free of machine-specific paths
        text += f"\n===== {s} ({time.time() - t0:.0f} s) =====\n{out}"
        print(f"      {s:<26} {'ok' if res.returncode == 0 else 'FAILED'}  ({time.time() - t0:.0f} s)", flush=True)
        if res.returncode != 0:
            log.write_text(text)
            print(out[-3000:])
            sys.exit(f"Stopped at {name}/{s}. See logs/{name}.log, fix it, then rerun with --from {i}")
    log.write_text(text)
if only in (None, len(STEPS) + 1):
    collect()
print(f"All steps finished in {(time.time() - t_all) / 60:.1f} min. Logs are in logs/.")
