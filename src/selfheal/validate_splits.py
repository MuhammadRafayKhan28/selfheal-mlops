"""CI data validation: schema + quality checks on the DVC-versioned splits, plus the leakage proof.

    python -m selfheal.validate_splits

Fails (exit 1) on missing/corrupted features, out-of-range values, non-binary labels,
time overlap between splits, or a transaction appearing in two splits.
"""
from __future__ import annotations

import json
import sys

from selfheal.config import get_config, resolve
from selfheal.features import TARGET
from selfheal.splits import load_splits
from selfheal.validation import validate_features


def main() -> int:
    cfg = get_config()
    s = load_splits()
    report, ok = {"splits": {}}, True
    for k, df in s.items():
        v = validate_features(df, cfg["validation"]["processed_tolerance"], name=k)
        failed = [c.name for c in v.checks if not c.passed]
        report["splits"][k] = {"rows": len(df), "fraud_rate": round(float(df[TARGET].mean()), 5),
                               "checks": len(v.checks), "failed": failed}
        ok &= v.passed
    leak = {
        "train_before_val": bool(s["train"]["ts"].max() < s["val"]["ts"].min()),
        "val_before_test": bool(s["val"]["ts"].max() < s["test"]["ts"].min()),
        "no_transaction_overlap": not (set(s["train"].trans_num) & set(s["test"].trans_num)
                                       or set(s["val"].trans_num) & set(s["test"].trans_num)
                                       or set(s["train"].trans_num) & set(s["val"].trans_num)),
    }
    report["leakage"] = leak
    ok &= all(leak.values())
    report["passed"] = bool(ok)
    out = resolve("reports/ci_data_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for k, r in report["splits"].items():
        print(f"  {k:<5} rows={r['rows']:>7} checks={r['checks']} failed={r['failed'] or 'none'}")
    print("  leakage:", leak)
    print(f"[data validation] {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
