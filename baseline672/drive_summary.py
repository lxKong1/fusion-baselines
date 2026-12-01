"""Aggregate real driving JSONL, checking identities before pooling training seeds."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean


def summarize(files, expected=None):
    rows, identities = [], set()
    cases = defaultdict(set)
    for path in files:
        lines = Path(path).read_text(encoding="utf8").splitlines()
        if not lines:
            raise ValueError("empty driving log: " + str(path))
        for line in lines:
            row = json.loads(line)
            case = (row["scene"], row["traffic_density"], row["seed"])
            model = (row["algo"], row["checkpoint_sha256"])
            if model + case in identities:
                raise ValueError("duplicate model/road/seed: " + str(model + case))
            identities.add(model + case)
            cases[model].add(case)
            if (row["outcome"] not in ("success", "collision", "off_road", "timeout")
                    or row["steps"] < 1 or not all(math.isfinite(row[k]) for k in ("reward", "cost"))
                    or row["cost"] not in (0., 1.)
                    or row["cost"] != float(row["outcome"] in ("collision", "off_road"))):
                raise ValueError("not a valid first-event rollout")
            rows.append(row)
    if not rows or len({m[0] for m in cases}) != 1:
        raise ValueError("supply complete logs for exactly one algorithm")
    first = next(iter(cases.values()))
    if any(x != first for x in cases.values()) or (expected is not None and len(first) != expected):
        raise ValueError("different or incomplete scene/seed sets across checkpoints")
    outcomes = Counter(row["outcome"] for row in rows)
    counts = {k: outcomes[k] for k in ("success", "collision", "off_road", "timeout")}
    return dict(algo=rows[0]["algo"], policies=len(cases), distinct_cases=len(first),
                episodes=len(rows), counts=counts, success_rate=outcomes["success"] / len(rows),
                mean_reward=mean(r["reward"] for r in rows), mean_cost=mean(r["cost"] for r in rows))


def verify_starts(files, expected=None):
    """Strict check across algorithms AND training seeds; reuse-mode logs are ineligible."""
    by_model = defaultdict(dict)
    for path in files:
        for line in Path(path).read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = (row["scene"], row["traffic_density"], row["seed"])
            model = (row["algo"], row["checkpoint_sha256"])
            digest = row.get("initial_obs_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("missing initial observation hash; evaluate with --fresh-env")
            if key in by_model[model]:
                raise ValueError("duplicate model/road/seed")
            by_model[model][key] = digest
    if len(by_model) < 2:
        raise ValueError("expected at least two policies for a paired comparison")
    first = next(iter(by_model.values()))
    if any(cases != first for cases in by_model.values()) or (expected is not None and len(first) != expected):
        raise ValueError("different case sets, incomplete test or mismatched initial observations")
    return dict(policies=len(by_model), matched_cases_per_policy=len(first),
                episodes=sum(map(len, by_model.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--expect-cases", type=int, help="number of unique road cases required per checkpoint")
    p.add_argument("--verify-starts", action="store_true",
                   help="check the initial observations match across all supplied policies")
    args = p.parse_args()
    result = (verify_starts if args.verify_starts else summarize)(args.files, args.expect_cases)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
