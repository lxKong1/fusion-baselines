"""Read CPQ gate-audit CSVs and/or compare paired, complete MetaDrive JSONLs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def gate(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "window_pass_rate" not in rows[0]:
        raise ValueError("expected a nonempty --gate-audit CSV: %s" % path)
    r = rows[-1]
    result = dict(step=int(r["step"]), policy_pass=int(r["actor_pass_n"]), logged_pass=int(r["record_pass_n"]),
                logged_qc_median=float(r["record_qc_median"]), window_updates=int(r["window_updates"]),
                window_pass_pct=100 * float(r["window_pass_rate"]), window_all_blocked=int(r["window_zero_batches"]))
    if "window_draws" in r:
        result.update(policy_draws_per_update=int(r["window_draws"]) // int(r["window_updates"]))
    for key in ("incident_reject", "success_reject", "terminal_auc"):
        if key in r:
            result[key] = float(r[key])
    return result


def drive_rows(path, episodes):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    seeds = [r["seed"] for r in rows]
    settings = {(r["scene"], r["traffic_density"]) for r in rows}
    hashes = {r["checkpoint_sha256"] for r in rows}
    if len(rows) != episodes or len(set(seeds)) != episodes or len(settings) != 1 or len(hashes) != 1:
        raise ValueError("incomplete, duplicated, or mixed driving results: %s" % path)
    return (settings.pop(), tuple(sorted(seeds))), {r["seed"]: r["outcome"] for r in rows}


def driving(path, episodes):
    settings, rows = drive_rows(path, episodes)
    return settings, dict(Counter(rows.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", nargs="+", type=Path)
    p.add_argument("--drives", nargs="+", type=Path)
    p.add_argument("--relative-to", type=Path, help="paired control JSONL: also count gained/lost arrivals by seed")
    p.add_argument("--episodes", type=int, default=10, help="expected episodes per policy in this paired set")
    args = p.parse_args()
    if not (args.metrics or args.drives) or args.episodes < 1 or (args.relative_to and not args.drives):
        p.error("specify metrics and/or drives, with a positive expected episode count")
    for path in args.metrics or ():
        print(path.name, json.dumps(gate(path), sort_keys=True))
    reference, ref_rows = drive_rows(args.relative_to, args.episodes) if args.relative_to else (None, {})
    for path in args.drives or ():
        settings, outcomes = drive_rows(path, args.episodes)
        counts = dict(Counter(outcomes.values()))
        if reference is not None and reference != settings:
            p.error("driving comparison requires the same scene, density, and seeds for every policy")
        reference = settings
        print(path.name, json.dumps(counts, sort_keys=True))
        if ref_rows:
            print("paired_vs", args.relative_to.name, json.dumps(dict(
                gained_arrivals=sum(v == "success" and ref_rows[s] != "success" for s, v in outcomes.items()),
                lost_arrivals=sum(v != "success" and ref_rows[s] == "success" for s, v in outcomes.items()))))


if __name__ == "__main__":
    main()
