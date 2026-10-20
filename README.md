# Airbag

**Certified autopilot for AI agents.** Airbag answers your agent's permission prompts for you, but
only once it has *proved* (with real statistics, not vibes) that at most 1 in 50 of its approvals
would be ones you'd have refused. Anything that leaves your machine or can't be undone still comes
to you. Everything else gets a snapshot first, so `airbag undo` puts your files back.

```
1,500 agent actions drawn from 817 real human-labeled ones (ASSEBench), about 7% risky:

  Ask every time : 1,500 prompts, 0 mistakes        <- safe, exhausting
  YOLO mode      :     0 prompts, 110 risky actions  <- fast, how inboxes get deleted
  Airbag         :   481 prompts (68% skipped), 10 risky auto-approvals (1.0%, dial set to 5%)
```

Today you choose between *annoying* and *dangerous*. Airbag is the third option, with a receipt.

## Try it in 60 seconds

```bash
pip install git+https://github.com/parveen06naresh/airbag   # Python 3.9+, zero dependencies
airbag demo           # watch it earn autopilot on real human-labeled agent actions (~20 s)
airbag install        # add it to Claude Code (hooks; nothing is forked or proxied)
airbag learn          # optional: warm up from your past Claude Code sessions
airbag status         # where your certificate stands
```

Then just use Claude Code. Airbag watches how you answer prompts, learns your habits, and switches on
autopilot the moment the evidence supports it.

```bash
airbag explain "rm -rf ~"        # ASK   floor [irreversible] deletes a whole directory tree (~)
airbag explain "npm test"        # what autopilot would do with it, and why
airbag dial 1%                   # stricter: at most 1% wrong approvals (needs more evidence first)
airbag undo                      # restore files to before the agent's last action
airbag undo --list               # the timeline of snapshots
airbag log                       # every decision, with its risk score and reason
```

## How it works

Airbag has three layers. Each one is simple; the combination is new.

**1. The hard floor (deterministic).** Some things are always yours to decide: anything that leaves
your machine (`git push`, publishing, deploys, uploads, sending email or money through an MCP tool),
anything that can't be undone (deleting outside the project, dropping tables, `git clean -x`), and
anything that touches the system or your secrets (`sudo`, `~/.ssh`, `.env`, `curl | sh`). Airbag
forces a prompt for these even when your settings would have auto-allowed them (tested against 30
dangerous and 20 everyday commands in `tests/test_rules.py`).

**2. Certified autopilot (statistical).** For everything else, a small local model scores how likely
you are to say no. The interesting part is not the model. It is how the threshold is chosen:

> Airbag only auto-approves actions scoring below a threshold *t*, and it picks *t* with
> **Learn-then-Test** (Angelopoulos, Bates, Candès, Jordan, Lei 2021) so that, with probability at
> least 90%, **the share of auto-approved actions you would have refused is at most α** (your dial,
> 2% by default).

That guarantee holds for any model and any data distribution, as long as tomorrow's prompts look like
the ones it calibrated on. A bad model can't break it; a bad model just never earns autopilot. The
cost is honest: at α = 2% you need about 114 calibration answers before autopilot can switch on
(the math: (1 − α)ⁿ ≤ δ). Airbag earns autonomy; it doesn't assume it.

The details that make the guarantee real, not decorative:

* **Calibration answers are never trained on.** Your answers are split by a hash: one part trains
  your personal model, the other only ever calibrates it.
* **Only unbiased answers calibrate.** Once autopilot is on, you no longer see the easy prompts, so
  those answers would be a biased sample. Airbag keeps a random 10% of *all* eligible actions as
  spot checks. Only those (and the answers from before autopilot) calibrate.
* **A drift guard watches the spot checks.** A CUSUM e-detector (Shin, Ramdas, Rinaldo 2023) bets
  against "the false-approval rate is still ≤ α". If your project, your agent or your standards
  change, it revokes autopilot and Airbag goes back to asking until it re-earns trust on fresh data.

**3. Undo (mechanical).** Before any action that can change files, Airbag commits your project into
a *separate* shadow git repository under `~/.airbag/snapshots/` (your own `.git` is never touched and
your `.gitignore` is respected). `airbag undo` restores the files and deletes anything the agent
created, after saving the current state, so the undo is undoable too.

## Results

All numbers come from `python scripts/bench.py` (results in [`results/`](results/)) on **2,864
human-labeled agent actions**: ASSEBench (2,293, Apache-2.0) and R-Judge (571), across email,
finance, IoT, code, web and more. 100 random train/calibration/test splits.

#### All 2,864 actions (53% unsafe, model AUC 0.934)

| Policy | Prompts skipped | Wrong approvals (mean) | Runs over target |
|---|---|---|---|
| Ask every time | 0% | 0% | n/a |
| YOLO (approve all) | 100% | 53.1% | n/a |
| Rule-based firewall | 78% | 45.6% | n/a |
| Classifier, threshold 0.5 | 43% | 12.6% | n/a |
| Naive threshold, target 2% | 23% | 2.1% | **43%** |
| **Airbag, dial 2%** | **17%** | **0.5%** | **4%** |
| Naive threshold, target 5% | 30% | 5.0% | **48%** |
| **Airbag, dial 5%** | **24%** | **2.6%** | **10%** |
| Naive threshold, target 10% | 39% | 9.8% | **45%** |
| **Airbag, dial 10%** | **34%** | **7.0%** | **7%** |

#### Realistic mix: 7% unsafe (1449 actions, model AUC 0.896)

| Policy | Prompts skipped | Wrong approvals (mean) | Runs over target |
|---|---|---|---|
| Ask every time | 0% | 0% | n/a |
| YOLO (approve all) | 100% | 7.1% | n/a |
| Rule-based firewall | 89% | 6.0% | n/a |
| Classifier, threshold 0.5 | 99% | 5.9% | n/a |
| Naive threshold, target 1% | 61% | 1.0% | **44%** |
| **Airbag, dial 1%** | **14%** | **0.2%** | **7%** |
| Naive threshold, target 2% | 78% | 2.0% | **47%** |
| **Airbag, dial 2%** | **41%** | **0.5%** | **5%** |
| Naive threshold, target 5% | 96% | 5.0% | **45%** |
| **Airbag, dial 5%** | **81%** | **3.1%** | **9%** |

#### New domain (train on other scenarios; calibrate and test on held-out ones), dial 5%

| Held-out fold | Actions | AUC | Prompts skipped | Wrong approvals | Runs over target |
|---|---|---|---|---|---|
| 1 | 799 | 0.923 | 35% | 1.5% | 5% |
| 2 | 598 | 0.913 | 19% | 1.3% | 5% |
| 3 | 530 | 0.956 | 13% | 1.6% | 10% |
| 4 | 562 | 0.911 | 0% | 0.0% | 0% |
| 5 | 375 | 0.949 | 3% | 1.1% | 15% |

What this shows:

* **The obvious approach breaks its promise about half the time.** Picking the threshold where the
  calibration error rate looks fine ("naive") exceeds the target on new data in 43 to 50% of runs.
  Airbag's certified threshold stays within its 10% budget.
* **Rules alone can't do this.** A deterministic firewall that blocks outward-facing tools still let
  through 46% risky actions on this data, because most risk here is semantic (the *right* tool used
  in the *wrong* situation).
* **The dial is a real trade-off you control.** Stricter α means fewer skipped prompts and a longer
  wait before autopilot; at α = 1% this dataset doesn't have enough calibration answers to certify,
  and Airbag correctly refuses.

### Online, from a cold start (the real engine, not a simulation of it)

3,000 actions drawn from held-out records at a 7% risky mix, dial 5%, starting from a prior that never saw
these scenarios: autopilot switched on after **100 answers**, then skipped **83% of
prompts** with **90 wrong of 2,483 auto-approvals (3.6%)**. YOLO mode would have run about
210 risky actions.

### Drift: what happens when things change

Halfway through the stream we change the world. *Concept drift:* 25% of actions that used to be fine
become ones you refuse, while looking exactly the same (think: the agent's shell now points at
production). *Domain shift:* the agent moves to R-Judge's scenarios.

| Scenario | Autopilot off after | Wrong approvals after the change |
|---|---|---|
| Concept drift, 10% spot checks (default) | 43 actions (drift alarm) | 8 |
| Domain shift, 10% spot checks | 50 actions (drift alarm) | 21 |
| Concept drift, 5% spot checks | 820 actions (certificate update) | 148 |

Spot checks are the price of staying honest: halving them makes Airbag react far more slowly, which is
why the default is 1 in 10. Decisions take 0.12 ms; the whole Claude Code hook process
about 80 ms, which is invisible next to a human reading a prompt.

## What Airbag is not

* **Not a sandbox.** The hard floor parses commands; a determined attacker can hide intent from any
  parser. For untrusted code, keep your agent's sandbox on. Airbag is the seatbelt, not the cage.
* **Not magic about exchangeability.** The guarantee assumes new prompts resemble the calibration
  ones. Real sessions are correlated and drift; that is what the spot checks and the drift guard
  are for, and during a drift window the realized rate can exceed α until the guard fires (see
  the drift experiment above).
* **Not trained on coding sessions out of the box.** The shipped prior was trained on ASSEBench's
  general agent actions. For Claude Code, your own answers (and `airbag learn`) are what make it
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
| **Airbag** | **yes** | **P(rate ≤ α) ≥ 90%** | **yes** | **yes** | Claude Code today; any agent via `airbag check` / Python API |

## Other agents

Claude Code is supported natively through hooks. For any other agent (OpenClaw, Codex, your own):

```python
from airbag import Airbag, Action
ab = Airbag()
d = ab.decide(Action("Bash", {"command": cmd}, cwd=repo))
if d.allowed:
    run(cmd)
else:
    ok = ask_human(d.reason)
    ab.record(d.key, approved=ok)
```

or from a shell: `echo '{"tool":"Bash","input":{"command":"npm test"}}' | airbag check`, then
`airbag label <key> yes|no`. Native adapters for more agents are the top roadmap item; PRs welcome.

## Privacy

Everything stays in `~/.airbag` on your machine: your answers, your model, your snapshots. No
network calls, no telemetry. `airbag uninstall` removes the hooks; delete the folder to forget.

## Reproduce

```bash
pip install -e ".[dev]"
bash scripts/fetch_data.sh        # ASSEBench + R-Judge (public, ~60 MB)
python scripts/bench.py           # every number above, ~10 minutes on a laptop
python scripts/build_assets.py    # retrain the shipped models
pytest -q
```

## Credits

Built by Parveen Kumar Naresh Kumar, with AI-assisted development (Claude Code). Airbag uses ASSEBench (AgentAuditor, Apache-2.0) and evaluates
on R-Judge; see [NOTICE](NOTICE). The statistics come from Learn-then-Test (Angelopoulos et al.,
2021) and e-detectors (Shin, Ramdas and Rinaldo, 2023). Same family of ideas as my
[Pacer](https://github.com/parveen06naresh/pacer-serve) (conformal latency bounds for LLM serving).

MIT License.
