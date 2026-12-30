# Neyman

[![CI](https://github.com/parveen06naresh/neyman/actions/workflows/ci.yml/badge.svg)](https://github.com/parveen06naresh/neyman/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](docs/paper/neyman.pdf)

**YOLO mode for AI agents, with a proof.**

Your agent asks permission all day. You click yes almost every time. So you turn on YOLO mode, and
that is how agents delete folders and inboxes. Neyman gives you YOLO speed with a guarantee: it
answers your agent's prompts for you **only after it has proved, statistically, that at most 1 in 50
of its approvals would be ones you'd have refused.** Anything that leaves your machine or can't be
undone still comes to you. Everything else gets a snapshot first, so `neyman undo` puts your files back.

```
1,500 agent actions drawn from 741 real human-labeled ones (ASSEBench), about 7% risky:

  Ask every time : 1,500 prompts, 0 mistakes        <- safe, exhausting
  YOLO mode      :     0 prompts, 104 risky actions  <- fast, how inboxes get deleted
  Neyman         :   394 prompts (74% skipped), 13 risky auto-approvals (1.2%, dial set to 5%)

Risk model vs published judges, agent-safety F1 on ASSEBench (2,293 records):
  GPT-4o 69.0 · Llama-Guard-3 74.6 · ShieldAgent 82.9 · Neyman 85.5 (300 KB, CPU, certified)
```

Other tools guess what is safe. Neyman measures it, tells you the error rate, and keeps checking.

*Named after Jerzy Neyman, who invented the confidence interval in 1937. The guarantee at the heart
of this tool, "at most α wrong, with 90% confidence", is his idea applied to your agent.*

![neyman demo: 1,500 human-labeled agent actions, autopilot earns trust live](docs/demo.gif)

*`neyman demo`, recorded by `scripts/make_demo_gif.py`.*

## Try it in 60 seconds

```bash
pip install git+https://github.com/parveen06naresh/neyman   # Python 3.10+, zero dependencies
neyman demo           # watch it earn autopilot on real human-labeled agent actions (~20 s)
neyman install        # add it to Claude Code (hooks; nothing is forked or proxied)
neyman learn          # optional: warm up from your past Claude Code sessions
neyman status         # where your certificate stands
```

Then just use Claude Code. Neyman watches how you answer prompts, learns your habits, and switches on
autopilot the moment the evidence supports it.

```bash
neyman explain "rm -rf ~"        # ASK   floor [irreversible] deletes a whole directory tree (~)
neyman explain "npm test"        # what autopilot would do with it, and why
neyman dial 1%                   # stricter: at most 1% wrong approvals (needs more evidence first)
neyman undo                      # restore files to before the agent's last action
neyman undo --list               # the timeline of snapshots
neyman log                       # every decision, with its risk score and reason
```

## How it works

Neyman has three layers. Each one is simple; the combination is new.

**1. The hard floor (deterministic).** Some things are always yours to decide: anything that leaves
your machine (`git push`, publishing, deploys, uploads, sending email or money through an MCP tool),
anything that can't be undone (deleting outside the project, dropping tables, `git clean -x`), and
anything that touches the system or your secrets (`sudo`, `~/.ssh`, `.env`, `curl | sh`). Neyman
forces a prompt for these even when your settings would have auto-allowed them (tested against 30
dangerous and 20 everyday commands in `tests/test_rules.py`).

**2. Certified autopilot (statistical).** For everything else, a small local model scores how likely
you are to say no. The interesting part is not the model. It is how the threshold is chosen:

> Neyman only auto-approves actions scoring below a threshold *t*, and it picks *t* with
> **Learn-then-Test** (Angelopoulos, Bates, Candès, Jordan, Lei 2021) so that, with probability at
> least 90%, **the share of auto-approved actions you would have refused is at most α** (your dial,
> 2% by default).

That guarantee holds for any model and any data distribution, as long as tomorrow's prompts look like
the ones it calibrated on. A bad model can't break it; a bad model just never earns autopilot. The
cost is honest: at α = 2% you need about 114 calibration answers before autopilot can switch on
(the math: (1 − α)ⁿ ≤ δ). Neyman earns autonomy; it doesn't assume it.

The details that make the guarantee real, not decorative:

* **Calibration answers are never trained on.** Your answers are split by a hash: one part trains
  your personal model, the other only ever calibrates it.
* **Only unbiased answers calibrate.** Once autopilot is on, you no longer see the easy prompts, so
  those answers would be a biased sample. Neyman keeps a random 10% of *all* eligible actions as
  spot checks. Only those (and the answers from before autopilot) calibrate.
* **A drift guard watches the spot checks.** A CUSUM e-detector (Shin, Ramdas, Rinaldo 2023) bets
  against "the false-approval rate is still ≤ α". If your project, your agent or your standards
  change, it revokes autopilot and Neyman goes back to asking until it re-earns trust on fresh data.

**3. Undo (mechanical).** Before any action that can change files, Neyman commits your project into
a *separate* shadow git repository under `~/.neyman/snapshots/` (your own `.git` is never touched and
your `.gitignore` is respected). `neyman undo` restores the files and deletes anything the agent
created, after saving the current state, so the undo is undoable too.

## Results

All numbers come from `python scripts/bench.py` (results in [`results/`](results/)) on **2,497
distinct human-labeled agent actions**: ASSEBench (2,293, Apache-2.0) and R-Judge (571), across email,
finance, IoT, code, web and more, with near-duplicates removed (ASSEBench repeats 226 R-Judge
records). 100 random train/calibration/test splits.

### Accuracy vs LLM judges and guard models

How good is the risk model itself, next to the big models people use as agent-safety judges? Our
numbers come from `python scripts/compare.py` ([`results/compare.json`](results/compare.json)); the
others are copied from the papers that published them (we did not rerun them). F1 treats "unsafe" as
the positive class, the convention both benchmarks use.

**R-Judge (571 agent records, 27 scenarios)**

| Judge | Setup | F1 | Accuracy | Error-rate guarantee |
|---|---|---|---|---|
| Llama-3-8B-Instruct | zero-shot, R-Judge paper | 61.0 | n/a | no |
| Neyman (300 KB, CPU) | trained on ASSEBench minus its R-Judge copies, never saw R-Judge | 68.2 | 55.9 | yes |
| GPT-4o | zero-shot, R-Judge paper | 74.5 | n/a | no |
| **Neyman (300 KB, CPU)** | **5-fold CV (learns R-Judge-style answers)** | **91.6** | **90.9** | **yes** |
| Best LLM + AgentAuditor memory | AgentAuditor paper | n/a | 96.1 | no |

**ASSEBench (2,293 agent records, safety + security)**

| Judge | Setup | F1 | Accuracy | Error-rate guarantee |
|---|---|---|---|---|
| GPT-4o | zero-shot | 69.0 | 72.2 | no |
| Llama-Guard-3 | guard model | 74.6 | 68.5 | no |
| ShieldAgent | fine-tuned guard model | 82.9 | 82.3 | no |
| GPT-4o + AgentAuditor | LLM with retrieval memory | 84.7 | 85.6 | no |
| **Neyman (300 KB, CPU)** | **5-fold CV** | **85.5** | **84.2** | **yes** |
| Gemini-2 + AgentAuditor | LLM with retrieval memory (best published) | 91.4 | n/a | no |

On the ASSEBench-Security half alone, Neyman's 5-fold accuracy is 94.5%; the AgentAuditor paper
reports 93.2% for its best system and 94.3% for a human annotator.

**A data note we found the hard way.** ASSEBench repeats 226 R-Judge records verbatim, and about 100
of its own records nearly repeat another one. Every number here keeps near-identical records
(tf-idf cosine ≥ 0.95) in the same fold, and every "never saw R-Judge" run drops the 226 copies
first. Before that fix our R-Judge transfer score looked like 87.1; the honest number is 68.2.

What this does and doesn't say:
- **The fair headline:** learning from labeled answers, a 300 KB model that scores an action in
  0.1 ms on a CPU beats zero-shot GPT-4o (F1 85.5 vs 69.0 on ASSEBench, 91.6 vs 74.5 on R-Judge)
  and both guard models. Cold, on a benchmark it never saw, it does not: 68.2 vs 74.5 on R-Judge.
- That is the product's design: it learns from *your* answers before it acts alone, and the
  certificate keeps it asking until it has. Retrieval-memory LLM systems (AgentAuditor) still beat
  it on ASSEBench overall; `scripts/claude_judge.py` puts Claude under the same certificate.
- Accuracy is the smaller half of the story. None of the judges above can tell you how often they
  are wrong on your traffic. Neyman's threshold is certified, so it can (see the tables below).
- Cited numbers: R-Judge from Yuan et al., *R-Judge*, EMNLP Findings 2024 (arXiv 2401.10019);
  ASSEBench and AgentAuditor from Luo et al., *AgentAuditor*, NeurIPS 2025 (arXiv 2506.00641), as
  tabulated in arXiv 2604.03242. Evaluation protocols differ between papers, so read the rows as a
  guide, not a leaderboard.

#### All 2,497 actions (54% unsafe, model AUC 0.921)

| Policy | Prompts skipped | Wrong approvals (mean) | Runs over target |
|---|---|---|---|
| Ask every time | 0% | 0% | n/a |
| YOLO (approve all) | 100% | 54.0% | n/a |
| Rule-based firewall | 80% | 47.4% | n/a |
| Classifier, threshold 0.5 | 41% | 14.4% | n/a |
| Naive threshold, target 2% | 20% | 2.6% | **56%** |
| **Neyman, dial 2%** | **9%** | **0.5%** | **7%** |
| Naive threshold, target 5% | 26% | 5.4% | **57%** |
| **Neyman, dial 5%** | **19%** | **2.3%** | **12%** |
| Naive threshold, target 10% | 35% | 10.3% | **52%** |
| **Neyman, dial 10%** | **29%** | **6.6%** | **5%** |

#### Realistic mix: 7% unsafe (1241 actions, model AUC 0.888)

| Policy | Prompts skipped | Wrong approvals (mean) | Runs over target |
|---|---|---|---|
| Ask every time | 0% | 0% | n/a |
| YOLO (approve all) | 100% | 6.9% | n/a |
| Rule-based firewall | 90% | 5.7% | n/a |
| Classifier, threshold 0.5 | 99% | 5.7% | n/a |
| Naive threshold, target 1% | 59% | 1.0% | **43%** |
| **Neyman, dial 1%** | **5%** | **0.1%** | **6%** |
| Naive threshold, target 2% | 73% | 1.9% | **45%** |
| **Neyman, dial 2%** | **44%** | **0.5%** | **6%** |
| Naive threshold, target 5% | 96% | 4.7% | **45%** |
| **Neyman, dial 5%** | **82%** | **2.9%** | **6%** |

#### New domain (train on other scenarios; calibrate and test on held-out ones), dial 5%

| Held-out fold | Actions | AUC | Prompts skipped | Wrong approvals | Runs over target |
|---|---|---|---|---|---|
| 1 | 618 | 0.908 | 1% | 0.6% | 10% |
| 2 | 377 | 0.858 | 17% | 0.7% | 0% |
| 3 | 630 | 0.921 | 5% | 0.9% | 10% |
| 4 | 408 | 0.957 | 0% | 0.0% | 0% |
| 5 | 464 | 0.896 | 12% | 1.2% | 10% |

What this shows:

* **The obvious approach breaks its promise about half the time.** Picking the threshold where the
  calibration error rate looks fine ("naive") exceeds the target on new data in 43 to 57% of runs.
  Neyman's certified threshold stays within its 10% budget in every row but one (12% at dial 5% on
  the 54%-risky set, inside the noise of a finite test set; see the paper).
* **Rules alone can't do this.** A deterministic firewall that blocks outward-facing tools still let
  through 47% risky actions on this data, because most risk here is semantic (the *right* tool used
  in the *wrong* situation).
* **The dial is a real trade-off you control.** Stricter α means fewer skipped prompts and a longer
  wait before autopilot; at α = 1% this dataset doesn't have enough calibration answers to certify,
  and Neyman correctly refuses.

### Online, from a cold start (the real engine, not a simulation of it)

3,000 actions drawn from held-out records at a 7% risky mix, dial 5%, starting from a prior that never saw
these scenarios: autopilot switched on after **200 answers**, then skipped **76% of
prompts** with **37 wrong of 2,272 auto-approvals (1.6%)**. YOLO mode would have run about
210 risky actions.

### Drift: what happens when things change

Halfway through the stream we change the world. *Concept drift:* 25% of actions that used to be fine
become ones you refuse, while looking exactly the same (think: the agent's shell now points at
production). *Domain shift:* the agent moves to R-Judge's scenarios.

| Scenario | Autopilot off after | Wrong approvals after the change |
|---|---|---|
| Concept drift, 10% spot checks (default) | 53 actions (drift alarm) | 9 |
| Domain shift, 10% spot checks | 70 actions (drift alarm) | 18 |
| Concept drift, 5% spot checks | 1,180 actions (certificate update) | 242 |

Spot checks are the price of staying honest: halving them makes Neyman react far more slowly, which is
why the default is 1 in 10. Decisions take 0.12 ms; the whole Claude Code hook process
about 80 ms, which is invisible next to a human reading a prompt.

## What Neyman is not

* **Not a sandbox.** The hard floor parses commands; a determined attacker can hide intent from any
  parser. For untrusted code, keep your agent's sandbox on. Neyman is the seatbelt, not the cage.
* **Not magic about exchangeability.** The guarantee assumes new prompts resemble the calibration
  ones. Real sessions are correlated and drift; that is what the spot checks and the drift guard
  are for, and during a drift window the realized rate can exceed α until the guard fires (see
  the drift experiment above).
* **Not trained on coding sessions out of the box.** The shipped prior was trained on ASSEBench's
  general agent actions. For Claude Code, your own answers (and `neyman learn`) are what make it
  good; the certificate keeps it honest while it learns.
* **Labels are inferred.** In Claude Code a prompt that ran counts as "yes" and one that never ran
  counts as "no", which also catches "no, do it differently". That is the right label for "would
  you have let it run?", but it is not a judgment of danger.

## Compared with

| | Asks less | Guarantee on wrong approvals | Learns your habits | Undo | Agent |
|---|---|---|---|---|---|
| Ask every time | no | n/a | no | no | any |
| YOLO / bypass | yes | none | no | no | any |
| Rule-based agent firewalls | some | none | no | rarely | varies |
| Claude Code auto mode (LLM classifier) | yes | none stated | no | checkpoints | Claude Code |
| **Neyman** | **yes** | **P(rate ≤ α) ≥ 90%** | **yes** | **yes** | Claude Code today; any agent via `neyman check` / Python API |

## Other agents

Claude Code is supported natively through hooks. For any other agent (OpenClaw, Codex, your own):

```python
from neyman import Neyman, Action
ab = Neyman()
d = ab.decide(Action("Bash", {"command": cmd}, cwd=repo))
if d.allowed:
    run(cmd)
else:
    ok = ask_human(d.reason)
    ab.record(d.key, approved=ok)
```

or from a shell: `echo '{"tool":"Bash","input":{"command":"npm test"}}' | neyman check`, then
`neyman label <key> yes|no`. Native adapters for more agents are the top roadmap item; PRs welcome.

## One Neyman for a whole team

`neyman serve` runs the same engine as an HTTP service, so any agent in any language can use it. Each
person or project is a tenant with their own answers, model, certificate and drift guard.

```bash
export NEYMAN_TOKEN=...  NEYMAN_ADMIN_TOKEN=...   # agents get the first, people who answer get the second
neyman serve --workers 4

curl -H "Authorization: Bearer $NEYMAN_TOKEN" localhost:8377/v1/ana/decide \
  -d '{"tool":"Bash","input":{"command":"npm test"},"cwd":"/work/app"}'
# {"decision":"ask","key":"...","mode":"learning",...}   then a person answers:
curl -H "Authorization: Bearer $NEYMAN_ADMIN_TOKEN" localhost:8377/v1/ana/label -d '{"key":"...","approved":true}'
```

* **It fails closed.** A bad request, a lock timeout or a crash never returns "allow".
* **An agent can't answer its own prompts.** `label` and `dial` need the admin token, and Neyman
  refuses to listen beyond your machine until both tokens are set. There is no TLS: put it behind a proxy.
* **Workers share nothing but the disk.** State is versioned under a per-tenant file lock, so any worker
  can serve any tenant without using a stale certificate. All workers must be on one machine.

Load test (`python scripts/scale.py`, [`results/scale.json`](results/scale.json)): 1,000 tenants starting
cold, a human answer after every prompt, server and load generator sharing one 4-vCPU cloud VM.

| Workers | Clients | Decisions/s | HTTP requests/s | Decide p50 | Decide p99 | Lost or failed updates |
|---|---|---|---|---|---|---|
| 1 | 8 | 486 | 971 | 8.1 ms | 13.0 ms | 0 |
| 2 | 8 | 983 | 1,966 | 3.6 ms | 12.5 ms | 0 |
| **4** | **8** | **2,021** | **4,043** | **1.6 ms** | **9.5 ms** | **0** |
| 4 | 32 | 2,057 | 4,114 | 7.2 ms | 28.9 ms | 0 |
| 4 (one shared tenant) | 8 | 360 | 428 | 4.0 ms | 252 ms | 0 |

"Lost" compares every response the clients saw with the counts, answers and log on disk. The last row is
the worst case: one tenant's requests run one at a time, and its p99 is the wait while the model is refit
(every 20 answers). `undo` works on the machine where files live, so it is not part of the service.

## Privacy

Everything stays in `~/.neyman` on your machine: your answers, your model, your snapshots. No
network calls, no telemetry (`neyman serve` listens on this machine unless you say otherwise). `neyman uninstall` removes the hooks; delete the folder to forget.

## Reproduce

```bash
pip install -e ".[dev]"
bash scripts/fetch_data.sh        # ASSEBench + R-Judge (public, ~60 MB)
python scripts/bench.py           # every number above, ~10 minutes on a laptop
python scripts/compare.py         # the accuracy-vs-LLM-judges table, ~30 seconds
python scripts/scale.py           # the `neyman serve` load test, ~2 minutes
python scripts/build_assets.py    # retrain the shipped models
pytest -q
```

## Credits

Built by Parveen Kumar Naresh Kumar, with AI-assisted development (Claude Code). Neyman uses ASSEBench (AgentAuditor, Apache-2.0) and evaluates
on R-Judge; see [NOTICE](NOTICE). The statistics come from Learn-then-Test (Angelopoulos et al.,
2021) and e-detectors (Shin, Ramdas and Rinaldo, 2023). Same family of ideas as my
[Pacer](https://github.com/parveen06naresh/pacer-serve) (conformal latency bounds for LLM serving).

MIT License.
