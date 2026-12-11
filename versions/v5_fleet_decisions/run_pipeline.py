"""Full v5 pipeline on top of the v4 model outputs and the v0 features.
python versions/v5_fleet_decisions/run_pipeline.py   (see README.md for what must exist first)"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STAGES=["gap_evidence.py","evaluate.py","prior_experiments.py","paired_reports.py","encounter_graph.py",
        "robust_allocation.py","rank_stack.py","action_support.py","compose.py","deployment_check.py","finalize.py"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true",help="Recompute deployment decisions and score checks from cached experiments")
    args=parser.parse_args()
    stages=STAGES[-2:] if args.verify_only else STAGES
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",DARK_FLEET_REFIT="1")
    for stage in stages:
        print(f"Running {stage}",flush=True)
        subprocess.run([sys.executable,"-B","-u",str(HERE/stage)],cwd=HERE,env=env,check=True)
    subprocess.run([sys.executable,"-B",str(HERE/"export_inputs.py")],cwd=HERE,env=env,check=True)
    path=HERE.parents[1]/"runs"/"v5_fleet_decisions"/"submission.csv"
    checksum=hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path.name} SHA-256 {checksum}")


if __name__=="__main__":
    main()
