"""NEWS2 test count and prediction time of the numpy forward pass on this machine."""
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ai.config import CFG, ROOT
from ai.experiments.common import EV
from ai.data_prep import load_splits
from ai.export import ART
from ai.infer_numpy import load_model, predict_proba
from ai.masking import eval_mask


def news2_tests() -> str:
    """Summary line of the NEWS2 tests, run now."""
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "tests/test_news2.py"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()
    return out[-1]


def e7(run):
    """Median and 95th percentile time of one case through the numpy model (one row, 1000 masked test cases)."""
    model = load_model(ART / "model.json")
    X = load_splits(CFG["split"]["seed"])[0][run.split][0]
    X = eval_mask(X, 0.5, CFG["masking"]["eval_seed"], copies=EV["speed_cases"] // len(X) + 1)[:EV["speed_cases"]]
    ms = []
    for x in X:
        t = time.perf_counter()
        predict_proba(model, x[None])
        ms.append((time.perf_counter() - t) * 1000)
    row = {"news2_tests": news2_tests(), "cases": len(ms), "median_ms": np.median(ms), "p95_ms": np.percentile(ms, 95),
           "where": "this laptop, numpy, one case per call"}
    run.table("e7_speed", pd.DataFrame([row]))

