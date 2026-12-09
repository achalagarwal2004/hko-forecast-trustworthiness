"""Run the whole Task 1 pipeline in order and save each step's printout to logs/.

    python3 run_all.py              # rebuild from the raw files already in data/raw/
    python3 run_all.py --download   # re-download raw data first (~15 min)

Needs: Python 3.10+, pandas, numpy, matplotlib, scikit-learn, statsmodels, requests.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("00_tests", ["tests/test_wind_parser.py"]),
    ("01_build_dataset", ["src/build_dataset.py"]),
    ("02_data_quality", ["src/data_quality.py"]),
    ("03_analyse", ["src/analyse.py"]),
    ("04_metrics_advanced", ["src/metrics_advanced.py"]),
    ("05_figures_advanced", ["src/figures_advanced.py"]),
    ("06_seasonal_analysis", ["src/seasonal_analysis.py"]),
    ("07_verify_numbers", ["verify_numbers.py"]),
]
if "--download" in sys.argv:
    STEPS = [("fetch_actuals", ["src/fetch_actuals.py"]),
             ("fetch_forecasts", ["src/fetch_forecasts.py"])] + STEPS

(HERE / "logs").mkdir(exist_ok=True)
for name, args in STEPS:
    print(f"--> {name}", flush=True)
    res = subprocess.run([sys.executable, *args], cwd=HERE, capture_output=True, text=True)
    text = res.stdout + (("\n[stderr]\n" + res.stderr) if res.stderr.strip() else "")
    (HERE / "logs" / f"{name}.log").write_text(text)
    if name == "02_data_quality":          # the audit doubles as a data file
        (HERE / "data" / "data_quality_report.txt").write_text(res.stdout)
    if res.returncode != 0:
        print(text[-3000:])
        sys.exit(f"step {name} failed - see logs/{name}.log")
print("all steps finished - see logs/")
