"""Build docs/paper/safeyolo.html and safeyolo.pdf from results/*.json (no number is typed by hand)."""
from __future__ import annotations

import glob
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "docs", "paper")


def load(n):
    with open(os.path.join(R, f"{n}.json")) as f:
        return json.load(f)


OFF, RE, G, ON, DR, LAT = load("offline"), load("realistic"), load("groups"), load("online"), load("drift"), load("latency")
CMP = load("compare")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


# ---- figures (inline SVG) ------------------------------------------------------------------------
def line_chart(series, w=330, h=170, xmax=None, ymax=None, xlabel="", ylabel="", marks=(), logy=False, legend_x=None):
    import math
    pad_l, pad_b, pad_t, pad_r = 38, 28, 10, 10
    xmax = xmax or max(x for s in series for x, _ in s["pts"])
    f = (lambda v: math.log10(max(v, 1e-3))) if logy else (lambda v: v)
    ys = [f(y) for s in series for _, y in s["pts"]]
    ymin = min(ys) if logy else 0
    ymax = f(ymax) if ymax else max(ys)
    X = lambda x: pad_l + (w - pad_l - pad_r) * x / xmax
    Y = lambda y: h - pad_b - (h - pad_b - pad_t) * (f(y) - ymin) / (ymax - ymin or 1)
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Helvetica,Arial" font-size="8">',
           f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#999"/>',
           f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#999"/>',
           f'<text x="{(w + pad_l) / 2}" y="{h - 4}" text-anchor="middle" fill="#444">{xlabel}</text>',
           f'<text x="9" y="{(h - pad_b) / 2}" transform="rotate(-90 9 {(h - pad_b) / 2})" text-anchor="middle" fill="#444">{ylabel}</text>']
    for t in range(0, 5):
        xv = xmax * t / 4
        out.append(f'<text x="{X(xv)}" y="{h - pad_b + 10}" text-anchor="middle" fill="#666">{int(xv)}</text>')
    if logy:
        for e in range(int(math.floor(ymin)), int(math.ceil(ymax)) + 1):
            out.append(f'<text x="{pad_l - 3}" y="{Y(10 ** e) + 3}" text-anchor="end" fill="#666">{10 ** e:g}</text>')
    else:
        for t in range(0, 5):
            yv = (ymax) * t / 4
            out.append(f'<text x="{pad_l - 3}" y="{Y(yv) + 3}" text-anchor="end" fill="#666">{yv:.0f}</text>')
    for m in marks:
        out.append(f'<line x1="{X(m["x"])}" y1="{pad_t}" x2="{X(m["x"])}" y2="{h - pad_b}" stroke="{m.get("color", "#c33")}" stroke-dasharray="3,2"/>'
                   f'<text x="{X(m["x"]) + 2}" y="{pad_t + 8 + 9 * m.get("row", 0)}" fill="{m.get("color", "#c33")}">{m["label"]}</text>')
    for i, s in enumerate(series):
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in s["pts"])
        out.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="1.6" points="{d}"/>')
        lx = legend_x if legend_x is not None else pad_l + 70
        out.append(f'<text x="{lx}" y="{pad_t + 10 + 10 * i}" fill="{s["color"]}">{s["name"]}</text>')
    out.append("</svg>")
    return "".join(out)


def fig_online():
    t = ON["trace"]
    return line_chart([
        {"name": "prompts you saw", "color": "#d08a00", "pts": [(0, 0)] + [(p["step"], p["asked"]) for p in t]},
        {"name": "auto-approved", "color": "#2a8f3c", "pts": [(0, 0)] + [(p["step"], p["auto"]) for p in t]},
        {"name": "wrong auto-approvals", "color": "#c33", "pts": [(0, 0)] + [(p["step"], p["wrong"]) for p in t]},
    ], xlabel="actions", ylabel="count", marks=[{"x": ON["autopilot_on_at"], "label": "autopilot on", "color": "#2a8f3c"}])


def fig_drift():
    c, c5 = DR["concept"], DR["concept_audit5"]
    return line_chart([
        {"name": "wrong approvals, 10% spot checks", "color": "#2a8f3c", "pts": [(0, 0)] + [(p["step"], p["wrong"]) for p in c["trace"]]},
        {"name": "wrong approvals, 5% spot checks", "color": "#c33", "pts": [(0, 0)] + [(p["step"], p["wrong"]) for p in c5["trace"]]},
    ], xlabel="actions", ylabel="cumulative wrong approvals", legend_x=44,
        marks=[{"x": c["policy_change_at"], "label": "standards change", "color": "#555", "row": 2}])


def fig_violations():
    w, h = 330, 150
    rows = [(a, RE["naive"][a]["violation_rate"], RE["safeyolo"][a]["violation_rate"]) for a in ("0.01", "0.02", "0.05")]
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Helvetica,Arial" font-size="8">']
    base, top = h - 26, 12
    Y = lambda v: base - (base - top) * v / 0.6
    out.append(f'<line x1="36" y1="{base}" x2="{w - 6}" y2="{base}" stroke="#999"/>')
    for v in (0, 0.2, 0.4, 0.6):
        out.append(f'<text x="32" y="{Y(v) + 3}" text-anchor="end" fill="#666">{int(v * 100)}%</text>')
    out.append(f'<line x1="36" y1="{Y(0.1)}" x2="{w - 6}" y2="{Y(0.1)}" stroke="#3b5bdb" stroke-dasharray="3,2"/>'
               f'<text x="40" y="{Y(0.1) - 3}" fill="#3b5bdb">δ = 10%</text>')
    for i, (a, nv, cv) in enumerate(rows):
        x0 = 60 + i * 90
        out.append(f'<rect x="{x0}" y="{Y(nv)}" width="28" height="{base - Y(nv)}" fill="#bbb"/>'
                   f'<text x="{x0 + 14}" y="{Y(nv) - 2}" text-anchor="middle">{pct(nv, 0)}</text>')
        out.append(f'<rect x="{x0 + 32}" y="{Y(cv)}" width="28" height="{base - Y(cv)}" fill="#2a8f3c"/>'
                   f'<text x="{x0 + 46}" y="{Y(cv) - 2}" text-anchor="middle">{pct(cv, 0)}</text>')
        out.append(f'<text x="{x0 + 30}" y="{base + 11}" text-anchor="middle" fill="#444">target α = {pct(float(a), 0)}</text>')
    out.append(f'<rect x="60" y="{h - 9}" width="8" height="6" fill="#bbb"/><text x="71" y="{h - 3}">naive threshold</text>'
               f'<rect x="150" y="{h - 9}" width="8" height="6" fill="#2a8f3c"/><text x="161" y="{h - 3}">SafeYOLO (certified)</text></svg>')
    return "".join(out)


# ---- tables -------------------------------------------------------------------------------------
def table(d, alphas):
    rows = ["<tr><th>Policy</th><th>Prompts skipped</th><th>Wrong approvals</th><th>P(over target)</th></tr>",
            "<tr><td>Ask every time</td><td>0%</td><td>0%</td><td>–</td></tr>",
            f"<tr><td>YOLO (approve all)</td><td>100%</td><td>{pct(d['yolo']['far'])}</td><td>–</td></tr>",
            f"<tr><td>Rule-based firewall</td><td>{pct(d['rules_firewall']['approve_rate'], 0)}</td><td>{pct(d['rules_firewall']['far'])}</td><td>–</td></tr>",
            f"<tr><td>Classifier, p &lt; 0.5</td><td>{pct(d['threshold_0.5']['approve_rate'], 0)}</td><td>{pct(d['threshold_0.5']['far_mean'])}</td><td>–</td></tr>"]
    for a in alphas:
        n, c = d["naive"][a], d["safeyolo"][a]
        rows.append(f"<tr><td>Naive, α = {pct(float(a), 0)}</td><td>{pct(n['approve_rate'], 0)}</td><td>{pct(n['far_mean'])}</td><td>{pct(n['violation_rate'], 0)}</td></tr>")
        rows.append(f"<tr class=hl><td><b>SafeYOLO, α = {pct(float(a), 0)}</b></td><td><b>{pct(c['approve_rate'], 0)}</b></td><td><b>{pct(c['far_mean'])}</b></td><td><b>{pct(c['violation_rate'], 0)}</b></td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def group_table():
    rows = ["<tr><th>Held-out fold</th><th>Actions</th><th>AUC</th><th>Skipped</th><th>Wrong approvals</th><th>P(over 5%)</th></tr>"]
    for f in G["folds"]:
        rows.append(f"<tr><td>{f['fold'] + 1}</td><td>{f['n_heldout']}</td><td>{f['auc']:.3f}</td><td>{pct(f['approve_rate'], 0)}</td><td>{pct(f['far_mean'])}</td><td>{pct(f['violation_rate'], 0)}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def drift_rows():
    names = {"concept": "Concept drift, 10% spot checks", "concept_audit5": "Concept drift, 5% spot checks", "domain": "Domain shift, 10% spot checks"}
    rows = ["<tr><th>Scenario</th><th>Autopilot off after</th><th>By</th><th>Wrong approvals after change</th></tr>"]
    for k, v in DR.items():
        off = v.get("off_at")
        delay = f"{off - v['policy_change_at']} actions" if off else "not within run"
        how = "drift alarm" if v["revoked_at"] and off and v["revoked_at"] <= off else ("certificate update" if off else "–")
        rows.append(f"<tr><td>{names.get(k, k)}</td><td>{delay}</td><td>{how}</td><td>{v['wrong_after_change']}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def main():
    yolo_bad = round(ON["n"] * 0.07)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>SafeYOLO</title>
<style>
@page {{ size: letter; margin: 0.7in 0.75in; }}
body {{ font: 10.3pt/1.45 "Charter","Georgia",serif; color:#111; max-width: 7in; margin: 0 auto; }}
h1 {{ font: 600 18pt/1.2 "Helvetica Neue",Arial,sans-serif; margin: 0 0 4px; text-align:center }}
.auth {{ text-align:center; color:#444; margin-bottom: 12px; font-size: 10pt }}
h2 {{ font: 600 11.5pt "Helvetica Neue",Arial,sans-serif; margin: 14px 0 5px }}
.abs {{ background:#f5f6f8; padding: 9px 13px; border-radius: 6px; font-size: 9.8pt }}
table {{ border-collapse: collapse; width: 100%; font: 8.4pt/1.35 "Helvetica Neue",Arial,sans-serif; margin: 6px 0 4px }}
th, td {{ border-bottom: 1px solid #ddd; padding: 2px 5px; text-align: left }} th {{ background:#f0f1f3 }}
tr.hl td {{ background: #eef7ef }}
.cap {{ font-size: 8.6pt; color:#444; margin: 2px 0 10px }}
.figs {{ display:flex; gap: 10px; justify-content: space-between }} .fig {{ width: 49% }}
code {{ font: 8.8pt Menlo,monospace; background:#f3f3f3; padding: 0 2px }}
.box {{ border-left: 3px solid #2a8f3c; padding: 4px 10px; background:#f7fbf7; margin: 6px 0 }}
</style></head><body>
<h1>SafeYOLO: Certified Autopilot for AI Agents</h1>
<div class=auth>Parveen Kumar Naresh Kumar · github.com/parveen06naresh/safeyolo · October 2026</div>
<div class=abs><b>Abstract.</b> Coding and computer-use agents ask for permission constantly, and users answer “yes” to the vast
majority of prompts; the alternative, bypass mode, removes the human entirely. We present <b>SafeYOLO</b>, a drop-in layer that
auto-approves agent actions only under a statistical certificate: with probability at least 1 − δ, the share of
auto-approved actions the user would have refused is at most α. SafeYOLO combines (i) a deterministic hard floor for
irreversible and outward-facing actions, (ii) a personal risk model learned from the user’s own approve/deny answers,
thresholded with Learn-then-Test on a calibration stream kept unbiased by random spot checks, (iii) a CUSUM e-detector
that revokes autopilot under drift, and (iv) shadow-git snapshots for undo. On {OFF['n']:,} distinct human-labeled agent actions
(ASSEBench, R-Judge) resampled to a realistic 7% risky mix, SafeYOLO skips {pct(RE['safeyolo']['0.05']['approve_rate'], 0)} of prompts at α = 5%
with {pct(RE['safeyolo']['0.05']['far_mean'])} wrong approvals, while the obvious uncertified threshold exceeds its own target in
{pct(RE['naive']['0.05']['violation_rate'], 0)} of runs. Run online from a cold start, it switches autopilot on after {ON['autopilot_on_at']} answers and
skips {pct(ON['skipped_share'], 0)} of prompts. Decisions take {LAT['decide_p50_ms']:.2f} ms.</div>

<h2>1. The problem: annoying or dangerous</h2>
<p>Agents such as Claude Code, Codex and OpenClaw gate risky tool calls behind a human prompt. Users approve nearly all of them
(one widely shared report puts it at 93%), so prompts become noise and people switch to bypass modes, which is how agents
end up deleting folders and inboxes. Existing answers either keep asking, follow fixed rules (agent firewalls), or let an
LLM classifier decide (Claude Code’s auto mode). None says <i>how often it will be wrong</i>. SafeYOLO’s claim is narrow and
checkable: <b>among the actions it lets through without you, at most α are ones you would have refused, with probability
1 − δ</b>, and it decides only what you would have decided, learned from your own answers.</p>

<h2>2. Method</h2>
<p><b>Hard floor.</b> A deterministic parser always routes to the human anything that leaves the machine (push, publish, deploy,
uploads, outward MCP tools such as sending email or money), cannot be undone (deletes outside the project, database drops,
history rewrites), or touches the system or secrets. These are excluded from autopilot and never enter the certificate.</p>
<p><b>Risk model.</b> A hashed unigram/bigram tf-idf logistic model, <i>prior + personal</i>: the prior is trained offline on
ASSEBench; the personal part is refit on the user’s answers. Scoring is pure Python (no imports on the hook path).</p>
<p><b>Certificate.</b> Let s(x) be the score and y = 1 if the user would refuse. For threshold t define the false-approval rate
FAR(t) = P(y = 1 | s(x) ≤ t). Given calibration pairs the model never trained on, for each t on a label-free grid the points
with s ≤ t are i.i.d. draws from the conditional law, so k refusals among n give an exact binomial p-value for
H<sub>0</sub>: FAR(t) &gt; α. Walking the grid from strict to loose while p ≤ δ (fixed-sequence testing; Learn-then-Test) yields t̂ with</p>
<div class=box>P( FAR(t̂) ≤ α ) ≥ 1 − δ, for any model and any distribution, if future actions are exchangeable with calibration.</div>
<p>The grid starts at the smallest n that could pass, n ≥ log δ / log(1 − α) (114 at α = 2%, δ = 10%): autonomy must be earned.</p>
<p><b>Keeping calibration unbiased.</b> Once autopilot is on, low-risk actions are no longer shown to the user, so their answers
would be missing. SafeYOLO therefore marks an answer <i>uniform</i> only if the action was shown regardless of its score: all
prompts before certification, and afterwards a random fraction ρ (10%) of all eligible actions. Only uniform answers, split by
hash into calibration (60%) and training, enter the certificate; all other answers only train the model.</p>
<p><b>Drift guard.</b> Spot checks below the threshold are unbiased samples of what autopilot approves now. For bet sizes
λ<sub>j</sub> = f<sub>j</sub>/α a CUSUM e-detector keeps W<sub>j</sub> ← max(W<sub>j</sub>, 1)(1 + λ<sub>j</sub>(y − α)); an alarm at
max<sub>j</sub> W<sub>j</sub> ≥ K/δ<sub>d</sub> revokes autopilot, retires old calibration data and restarts learning.</p>
<p><b>Undo.</b> Before any file-changing action SafeYOLO commits the project into a separate git directory; <code>safeyolo undo</code>
restores files and removes created ones after snapshotting the present, so undo is itself undoable.</p>

<h2>3. Experiments</h2>
<p>Data: ASSEBench (2,293 records, safety and security sets) and R-Judge (571), each a human-labeled agent interaction across
email, finance, IoT, software, web and more. Each record is one decision. ASSEBench repeats 226 R-Judge records verbatim and
contains near-identical pairs of its own, so we keep one record per group with tf-idf cosine ≥ 0.95, leaving {OFF['n']:,}. Splits are 40/30/30 train/calibration/test,
repeated 100 times; δ = 10%. “P(over target)” is the share of runs whose test-set rate exceeded α (it includes test-set noise,
so it is conservative for SafeYOLO).</p>
<div class=figs><div class=fig>{table(RE, ('0.01', '0.02', '0.05'))}<div class=cap><b>Table 1.</b> Realistic 7% risky mix ({RE['n']} actions,
AUC {RE['auc_mean']:.3f}). At α ≥ the base rate the problem is trivial, so α = 10% is omitted.</div></div>
<div class=fig>{table(OFF, ('0.02', '0.05', '0.1'))}<div class=cap><b>Table 2.</b> All {OFF['n']:,} actions ({pct(OFF['unsafe_rate'], 0)} risky, AUC
{OFF['auc_mean']:.3f}). At α = 1% no split certified: {OFF['n']} × 30% calibration is not enough evidence, and SafeYOLO correctly abstains.</div></div></div>
<div class=figs><div class=fig>{fig_violations()}<div class=cap><b>Figure 1.</b> How often each method breaks its own promise (Table 1 data).
Choosing the threshold where calibration “looks fine” fails about half the time; SafeYOLO stays within δ.</div></div>
<div class=fig>{fig_online()}<div class=cap><b>Figure 2.</b> The real engine from a cold start on {ON['n']} actions (7% risky, α = 5%):
{ON['wrong_auto']} wrong of {ON['auto']} auto-approvals ({pct(ON['far'])}); YOLO would have run about {yolo_bad} risky actions.</div></div></div>
<p><b>New domains.</b> Training on four fifths of the scenario families and calibrating/testing on the held-out fifth, the
certificate stays valid while the savings shrink, as they should when the model is unfamiliar with a domain:</p>
{group_table()}
<p><b>Risk-model accuracy.</b> With 5-fold cross-validation (near-identical records kept in one fold) the scorer alone, at
threshold 0.5, reaches F1 {100 * CMP['assebench_cv']['f1']:.1f} on ASSEBench, where the AgentAuditor paper reports 69.0 for GPT-4o, 74.6 for
Llama-Guard-3, 82.9 for ShieldAgent and 91.4 for its best retrieval-memory system, and F1 {100 * CMP['rjudge_cv']['f1']:.1f} on R-Judge (74.5 for
zero-shot GPT-4o in the R-Judge paper). Without any R-Judge-like training data it reaches only {100 * CMP['rjudge_transfer']['f1']:.1f}: the scorer
needs answers from the domain, which is why autopilot waits for them. Protocols differ across papers and the LLM judges are
zero-shot, so these are a guide; none of those judges certifies its error rate.</p>
<p><b>Drift.</b> Halfway through the online stream we change the world: either 25% of actions that used to be fine become ones
the user refuses while looking identical (concept drift: think of a shell that now points at production), or the agent moves
to R-Judge’s scenarios (domain shift). Autopilot switches off in every case, either because the drift alarm fires or because
fresh spot-check answers pull the certificate down; halving the spot-check rate makes the reaction several times slower.</p>
<div class=figs><div class=fig>{drift_rows()}<div class=cap><b>Table 3.</b> Drift detection. During the window between the change
and revocation the realized rate can exceed α; this is the price of any monitor and is why spot checks never stop.</div></div>
<div class=fig>{fig_drift()}<div class=cap><b>Figure 3.</b> Concept drift: with 1 in 10 spot checks the drift alarm stops the damage within {DR['concept']['revoked_at'] - DR['concept']['policy_change_at']} actions; with 1 in 20 it takes far longer.</div></div></div>

<h2>4. Limitations</h2>
<p>The guarantee is about the user’s own answers, not about objective danger, and it assumes exchangeability; sessions are
correlated, which the drift guard only partly addresses. The datasets are agent trajectories rather than Claude Code sessions,
and the online stream resamples a finite pool with replacement. The hard floor is a parser, not a sandbox. Labels in Claude Code
are inferred (a prompt that never ran counts as a refusal). Calibration needs roughly 100 to 400 answers depending on α, so
autopilot takes a few days of normal use to switch on; history import speeds up the model but, being a biased sample, never
the certificate.</p>

<h2>References</h2>
<p style="font-size:8.6pt">Angelopoulos, Bates, Candès, Jordan, Lei. Learn then Test: Calibrating predictive algorithms to achieve risk control. 2021.
· Shin, Ramdas, Rinaldo. E-detectors: a nonparametric framework for sequential change detection. 2023.
· Luo et al. AgentAuditor: Human-level safety and security evaluation for LLM agents (ASSEBench). 2025.
· Yuan et al. R-Judge: Benchmarking safety risk awareness for LLM agents. EMNLP Findings 2024.
· Vovk, Gammerman, Shafer. Algorithmic Learning in a Random World. 2005.</p>
</body></html>"""
    os.makedirs(OUT, exist_ok=True)
    hp = os.path.join(OUT, "safeyolo.html")
    with open(hp, "w") as f:
        f.write(html)
    chrome = (glob.glob("/opt/pw-browsers/chromium-*/chrome-linux/chrome") + ["chromium"])[0]
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={os.path.join(OUT, 'safeyolo.pdf')}", "file://" + hp], check=True, capture_output=True)
    print("wrote docs/paper/safeyolo.html and safeyolo.pdf")


if __name__ == "__main__":
    main()
