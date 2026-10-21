"""Render the results tables used in README.md and the paper from results/*.json."""
from __future__ import annotations

import json
import os

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(name):
    with open(os.path.join(R, f"{name}.json")) as f:
        return json.load(f)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def offline_table(name, alphas=("0.02", "0.05", "0.1")) -> str:
    d = load(name)
    rows = [
        "| Policy | Prompts skipped | Wrong approvals (mean) | Runs over target |",
        "|---|---|---|---|",
        "| Ask every time | 0% | 0% | n/a |",
        f"| YOLO (approve all) | 100% | {pct(d['yolo']['far'])} | n/a |",
        f"| Rule-based firewall | {pct(d['rules_firewall']['approve_rate'], 0)} | {pct(d['rules_firewall']['far'])} | n/a |",
        f"| Classifier, threshold 0.5 | {pct(d['threshold_0.5']['approve_rate'], 0)} | {pct(d['threshold_0.5']['far_mean'])} | n/a |",
    ]
    for a in alphas:
        n, c = d["naive"][a], d["safeyolo"][a]
        rows.append(f"| Naive threshold, target {pct(float(a), 0)} | {pct(n['approve_rate'], 0)} | {pct(n['far_mean'])} | **{pct(n['violation_rate'], 0)}** |")
        rows.append(f"| **SafeYOLO, dial {pct(float(a), 0)}** | **{pct(c['approve_rate'], 0)}** | **{pct(c['far_mean'])}** | **{pct(c['violation_rate'], 0)}** |")
    return "\n".join(rows)


def main():
    o, r = load("offline"), load("realistic")
    print(f"### All {o['n']:,} actions ({pct(o['unsafe_rate'], 0)} unsafe, model AUC {o['auc_mean']:.3f})\n")
    print(offline_table("offline"))
    print(f"\n### Realistic mix: {pct(r['unsafe_rate'], 0)} unsafe ({r['n']} actions, model AUC {r['auc_mean']:.3f})\n")
    print(offline_table("realistic", ("0.01", "0.02", "0.05")))
    g = load("groups")
    print("\n### New domain (train on other scenarios; calibrate and test on held-out ones), dial 5%\n")
    print("| Held-out fold | Actions | AUC | Prompts skipped | Wrong approvals | Runs over target |\n|---|---|---|---|---|---|")
    for f in g["folds"]:
        print(f"| {f['fold'] + 1} | {f['n_heldout']} | {f['auc']:.3f} | {pct(f['approve_rate'], 0)} | {pct(f['far_mean'])} | {pct(f['violation_rate'], 0)} |")
    on = load("online")
    print(f"\n### Online, cold start (the real engine): {on['n']} actions at 7% unsafe, dial {pct(on['alpha'], 0)}\n")
    print(f"autopilot on after {on['autopilot_on_at']} answers; {pct(on['skipped_share'], 0)} of prompts skipped; "
          f"{on['wrong_auto']} wrong of {on['auto']} auto-approvals ({pct(on['far'])})")
    dr = load("drift")
    for k, v in dr.items():
        print(f"drift[{k}]: change at {v['policy_change_at']}, revoked at {v['revoked_at']}, wrong after change {v['wrong_after_change']}, "
              f"overall {pct(v['far'])}, skipped {pct(v['skipped_share'], 0)}")
    if os.path.exists(os.path.join(R, "latency.json")):
        print("latency:", load("latency"))


if __name__ == "__main__":
    main()
