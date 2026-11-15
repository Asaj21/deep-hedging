# File: src/results.py — new file, paste entire contents
"""
Run log for the whole project.

log_run() appends one row per (run, strategy) to outputs/results_log.csv, recording the run's
settings and the strategy's risk metrics. Rows with the same run_id and strategy are replaced,
so re-running a notebook never duplicates results.
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

RESULTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "results_log.csv"

SETTING_KEYS = [
    "model", "sigma_train", "sigma_test", "mu", "cost", "lam",
    "n_steps", "rebalance_per_day", "n_train", "n_test", "seed_test",
    "hidden", "n_layers", "epochs", "batch_size", "lr",
]
METRIC_KEYS = ["n_paths", "mean_pnl", "std_pnl", "entropic_risk", "cvar95", "cvar99"]
COLUMNS = ["timestamp_utc", "run_id", "phase", "strategy"] + SETTING_KEYS + METRIC_KEYS + ["notes"]


def risk_metrics(pnl, lam):
    """Mean, std, entropic risk and CVaR 95/99 (as positive losses) of a P&L sample."""
    pnl = np.asarray(pnl, dtype=float)
    losses = -pnl
    q95, q99 = np.quantile(losses, [0.95, 0.99])
    return {
        "n_paths": int(len(pnl)),
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std(ddof=1)),
        "entropic_risk": float((logsumexp(-lam * pnl) - np.log(len(pnl))) / lam),
        "cvar95": float(losses[losses >= q95].mean()),
        "cvar99": float(losses[losses >= q99].mean()),
    }


def log_run(run_id, phase, strategy, pnl, settings, notes="", path=RESULTS_PATH):
    """
    Record one strategy's result from one run.

    run_id    short unique name for the run, e.g. "p1_zero_cost"
    phase     project phase number
    strategy  e.g. "network", "black76_delta", "whalley_wilmott"
    pnl       array of terminal P&L on the evaluation paths
    settings  dict of run settings; keys not in SETTING_KEYS are ignored, missing ones left blank
    """
    path = Path(path)
    row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "run_id": run_id, "phase": phase, "strategy": strategy}
    row.update({k: settings.get(k) for k in SETTING_KEYS})
    row.update(risk_metrics(pnl, settings["lam"]))
    row["notes"] = notes

    new_row = pd.DataFrame([row], columns=COLUMNS)
    if path.exists():
        log = pd.read_csv(path)
        log = log[~((log["run_id"] == run_id) & (log["strategy"] == strategy))]   # replace, don't duplicate
        log = pd.concat([log, new_row], ignore_index=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = new_row
    log.to_csv(path, index=False)
    return row


def load_log(path=RESULTS_PATH):
    """Read the run log as a table."""
    return pd.read_csv(path)


if __name__ == "__main__":
    # Self-check on a temporary file: logging twice must leave one row, not two.
    import tempfile

    rng = np.random.default_rng(0)
    fake_pnl = rng.normal(0.0, 0.65, 10_000)
    settings = {"model": "gbm", "sigma_train": 0.30, "cost": 0.0, "lam": 1.0}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "test_log.csv"
        log_run("selfcheck", 0, "dummy", fake_pnl, settings, notes="first write", path=tmp_path)
        log_run("selfcheck", 0, "dummy", fake_pnl, settings, notes="second write", path=tmp_path)
        log_run("selfcheck", 0, "dummy_b", fake_pnl, settings, path=tmp_path)
        log = load_log(tmp_path)
        print(f"Rows after writing 'dummy' twice and 'dummy_b' once: {len(log)}   (should be 2)")
        print(f"Note on the 'dummy' row: {log.loc[log['strategy'] == 'dummy', 'notes'].iloc[0]!r}   (should be 'second write')")
        print(f"Entropic risk of N(0, 0.65^2) sample: {log['entropic_risk'].iloc[0]:.4f}   (theory: 0.65^2 / 2 = 0.2113)")
        print(f"Columns recorded: {len(log.columns)}")
    print(f"Real log will live at: {RESULTS_PATH}")