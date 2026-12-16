"""Step 5: the release gate. Promote a run only if it beats production on the same dataset.

Gate rules (both must hold):
  1. overall acc@3px(candidate) >= overall acc@3px(production) + --min-gain
  2. on every slice, acc@3px(candidate) >= acc@3px(production) - --max-slice-drop
On a pass: copy the run to models/matcher/v<N+1>/ and point production.json at it.
On a fail: exit code 1, production untouched.
"""
import argparse
import re
import sys
from datetime import datetime, timezone
from uuid import uuid4

from common import storage

METRIC = "acc@3px"


def load_eval(uri, dataset):
    bucket, prefix = storage.split_uri(uri)
    key = f"{prefix}/eval/{dataset}.json"
    if not storage.exists(bucket, key):
        sys.exit(f"missing {bucket}/{key}. Run: evaluate --model {uri} --dataset {dataset}")
    return storage.get_json(bucket, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, help="runs/<run_id>")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--min-gain", type=float, default=0.01, help="a tie is not an improvement")
    ap.add_argument("--max-slice-drop", type=float, default=0.0)
    args = ap.parse_args()

    if args.min_gain <= 0 or args.max_slice_drop != 0:
        ap.error("Project gate requires positive gain and zero slice regression")
    prod = storage.get_json("models", "matcher/production.json")
    prod_uri = f"models/matcher/{prod['version']}"
    cand_eval, prod_eval = load_eval(args.candidate, args.dataset), load_eval(prod_uri, args.dataset)

    for evaluation in (cand_eval, prod_eval):
        if evaluation.get("split") != "test" or evaluation.get("dataset") != args.dataset:
            sys.exit("Gate requires test evaluations on the requested dataset")
    c, p = cand_eval["overall"][METRIC], prod_eval["overall"][METRIC]
    checks = [(f"overall {METRIC}", c, p, c >= p + args.min_gain)]
    for name, stats in prod_eval["by_slice"].items():
        present = name in cand_eval["by_slice"]
        cs = cand_eval["by_slice"].get(name, {}).get(METRIC, 0.0)
        same_count = present and cand_eval["by_slice"][name]["n_pairs"] == stats["n_pairs"]
        checks.append((f"slice={name} {METRIC}", cs, stats[METRIC], same_count and cs >= stats[METRIC]))

    print(f"candidate {args.candidate} vs production {prod_uri} on dataset {args.dataset}")
    for name, cv, pv, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:28s} candidate={cv:.3f}  production={pv:.3f}")
    passed = all(ok for *_, ok in checks)
    decision_key = f"matcher/gate-decisions/{uuid4().hex}.json"
    decision = {
        "candidate": args.candidate, "production": prod_uri, "dataset": args.dataset,
        "decision": "PASS" if passed else "FAIL", "min_gain": args.min_gain,
        "max_slice_drop": args.max_slice_drop,
        "checks": [{"check": n, "candidate": cv, "production": pv, "passed": bool(ok)}
                   for n, cv, pv, ok in checks],
        "reason": "All checks passed" if passed else "; ".join(n for n, _, _, ok in checks if not ok),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if not passed:
        storage.put_json("models", decision_key, decision)
        sys.exit("gate FAILED: production unchanged")

    versions = [int(m.group(1)) for k in storage.list_keys("models", "matcher/v")
                if (m := re.match(r"matcher/v(\d+)/", k))]
    new_version = f"v{max(versions) + 1}"
    cand_bucket, cand_prefix = storage.split_uri(args.candidate)
    storage.copy_prefix(cand_bucket, cand_prefix, "models", f"matcher/{new_version}")
    storage.put_json("models", f"matcher/{new_version}/lineage.json", {
        "from_run": args.candidate, "dataset": args.dataset, "replaced": prod["version"],
        "gate": [{"check": n, "candidate": cv, "production": pv} for n, cv, pv, _ in checks],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
    })
    storage.put_json("models", "matcher/production.json", {"version": new_version, "previous": prod["version"]})
    decision["promoted_version"] = new_version
    storage.put_json("models", decision_key, decision)
    print(f"gate PASSED: production is now {new_version} (was {prod['version']})")


if __name__ == "__main__":
    main()