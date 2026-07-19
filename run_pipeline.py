"""End-to-end orchestrator.

    python run_pipeline.py               # full run
    python run_pipeline.py --from lgbm   # resume mid-pipeline

Stages: etl -> prophet -> lgbm -> shap -> simulate -> figures -> tableau
(BigQuery load is opt-in: python bigquery/load_to_bigquery.py)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("etl", "src/etl/spark_pipeline.py"),
    ("prophet", "src/models/prophet_forecaster.py"),
    ("lgbm", "src/models/lgbm_forecaster.py"),
    ("shap", "src/explain/shap_analysis.py"),
    ("simulate", "src/simulation/monte_carlo.py"),
    ("figures", "src/export/figures.py"),
    ("tableau", "src/export/tableau_extracts.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="etl",
                    choices=[s for s, _ in STAGES])
    ap.add_argument("--only", default=None, choices=[s for s, _ in STAGES])
    args = ap.parse_args()
    names = [s for s, _ in STAGES]
    todo = [args.only] if args.only else names[names.index(args.start):]
    for name, script in STAGES:
        if name not in todo:
            continue
        print(f"\n=== {name} ===")
        t0 = time.time()
        if subprocess.run([sys.executable, str(ROOT / script)]).returncode:
            raise SystemExit(f"stage '{name}' failed")
        print(f"=== {name} done in {time.time()-t0:.1f}s ===")
    print("\nDone. See results/, reports/figures/, tableau/extracts/")


if __name__ == "__main__":
    main()
