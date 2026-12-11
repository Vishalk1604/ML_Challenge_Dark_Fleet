#!/bin/bash
# Runs after nn1: second seed of the full model, then a sequence-only variant.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
$PY -u mine/seqnn.py --tag nn2 --seed 1 --epochs 30 > mine/log_nn2.txt 2>&1
$PY -u mine/seqnn.py --tag nn3 --seed 2 --epochs 30 --static none > mine/log_nn3.txt 2>&1
