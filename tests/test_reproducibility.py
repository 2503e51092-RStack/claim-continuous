import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED = ROOT / "repro" / "expected"


def test_sanitizer_wraps_claim_core_without_leakage():
    from claim_continuous.sanitizer import ContinuousSanitizer

    rng = np.random.default_rng(11)
    wd_tr = rng.normal(0.0, 10.0, size=200)
    sc_tr = 0.5 * wd_tr + rng.normal(0.0, 1.0, size=200)
    df_tr = pd.DataFrame({"words_diff": wd_tr, "kpi": sc_tr})

    san = ContinuousSanitizer(("words_diff",)).fit_sanitizer(df_tr, feature_cols=["kpi"])
    san.verify_train_fingerprint(df_tr)
    res = san.transform(df_tr)
    assert abs(np.corrcoef(df_tr["words_diff"], res["kpi"])[0, 1]) < 0.05


def test_repro_tables_match_expected(tmp_path):
    t1 = tmp_path / "table1_are.csv"
    t2 = tmp_path / "table2_gating_power.csv"
    t3 = tmp_path / "table3_dispositions.csv"
    meta = tmp_path / "metadata.json"

    subprocess.run([sys.executable, str(ROOT / "repro" / "table1_are.py"), "--out", str(t1)], check=True)
    subprocess.run(
        [sys.executable, str(ROOT / "repro" / "table2_gating_power.py"), "--out", str(t2), "--reps", "5000"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "repro" / "table3_dispositions.py"), "--out", str(t3), "--meta", str(meta), "--reps", "5000"],
        check=True,
    )

    m = json.loads(meta.read_text(encoding="utf-8"))
    assert m["reps"] == 5000
    assert m["alpha"] == 0.02

    for name, got_p in (("table1_are.csv", t1), ("table2_gating_power.csv", t2), ("table3_dispositions.csv", t3)):
        exp_df = pd.read_csv(EXPECTED / name)
        got_df = pd.read_csv(got_p)
        assert list(exp_df.columns) == list(got_df.columns)
        assert len(exp_df) == len(got_df)
        for col in exp_df.columns:
            if pd.api.types.is_numeric_dtype(exp_df[col]):
                diff = float(np.max(np.abs(exp_df[col].to_numpy(float) - got_df[col].to_numpy(float))))
                assert diff <= 1e-6, f"{name}.{col}: diff={diff}"
            else:
                assert (exp_df[col].astype(str) == got_df[col].astype(str)).all()
