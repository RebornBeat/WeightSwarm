#!/usr/bin/env python3
"""Regenerates docs/LEVER_STATUS.md from the lever registry (`weightswarm levers --json`).

The registry (crates/ws-foundry/src/levers.rs) is the single source of truth for the 120 levers; this file is a
readable rendering of it so the status of every lever can be reviewed in one place and diffed between commits.

    python3 scripts/gen_lever_status.py [path/to/weightswarm] > docs/LEVER_STATUS.md
"""
import json
import subprocess
import sys

binary = sys.argv[1] if len(sys.argv) > 1 else "weightswarm"
data = json.loads(subprocess.run([binary, "levers", "--json"], check=True, capture_output=True, text=True).stdout)
levers = data["levers"]
cov = data["coverage"]
order = {"Implemented": 0, "Partial": 1, "Planned": 2, "OutOfScope": 3}
label = {"Implemented": "implemented", "Partial": "partial", "Planned": "planned", "OutOfScope": "out of scope"}

print("# Acceleration-lever status (generated)\n")
print("Generated from `crates/ws-foundry/src/levers.rs` by `scripts/gen_lever_status.py`. Do not edit by hand: change the registry and regenerate.\n")
print(f"**{len(levers)} levers**: {cov['implemented']} implemented, {cov['partial']} partial, {cov['planned']} planned, {cov['out_of_scope']} out of scope (explicit non-goals).\n")
print("*Implemented* means the mechanism exists in this repository with tests. It does not mean a speed-up has been measured on every")
print("machine; `docs/results/` holds the measurements that exist. *Partial* rows say in their own words what is missing.\n")
for state in ("Partial", "Implemented", "OutOfScope", "Planned"):
    rows = [l for l in levers if l["implementation"] == state]
    if not rows:
        continue
    print(f"## {label[state].capitalize()} ({len(rows)})\n")
    print("| # | Lever | Layer | Research class | Where / what is missing |")
    print("|---:|---|---|---|---|")
    for l in sorted(rows, key=lambda x: x["id"]):
        mod = l["module"].replace("|", "\\|").replace("\n", " ")
        print(f"| {l['id']} | {l['name']} | {l['layer']} | {l['status']} | {mod} |")
    print()
