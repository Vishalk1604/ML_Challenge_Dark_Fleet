"""Compute the v0 baseline's behaviour families for all 65k ships from its cache."""
import sys, os
sys.path.insert(0, 'archive/v0_baseline_workspace')
from importlib import import_module
import pandas as pd
from dataset import load
permits = import_module('16_permits')
cond = import_module('11_conditional')
data = load()
cov = pd.read_parquet('archive/v0_baseline_workspace/cache/16_permits.parquet').reindex(data.index)
fam = permits.groups(data, cov)
orig = cond.groups(data)
out = pd.DataFrame({'family': fam, 'family11': orig, 'split': data.split})
out.to_parquet('artifacts/v0_family.parquet')
print(pd.crosstab(out.family, out.split))
