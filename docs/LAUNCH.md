# Launch kit

Everything below is literally true as of v0.1.0. Keep it that way: quote numbers only from
`results/*.json`, and say "student research project" on public posts (F1 rule).

## Before launch day (checklist)

1. Repo public at `github.com/parveen06naresh/safeyolo`, CI green, description:
   *Certified autopilot for AI agents: skip most permission prompts with a provable cap on wrong approvals, plus undo.*
   Topics: `ai-agents`, `claude-code`, `agent-safety`, `conformal-prediction`, `llm`, `guardrails`, `developer-tools`.
2. Publish to PyPI as `safeyolo` (`python -m build && twine upload dist/*`) so the README can say
   `pipx install safeyolo`. Until then the git URL works.
3. Record the demo: `safeyolo demo` in a clean terminal (it takes about 20 seconds). Use
   [vhs](https://github.com/charmbracelet/vhs) or asciinema to make `docs/demo.gif`, and put it at the top of the README.
4. Record a second 30-second clip: Claude Code tries `rm -rf ~` and SafeYOLO forces a prompt; then an
   Edit goes wrong and `safeyolo undo` restores the file.
5. Tag `v0.1.0` and create a GitHub release with the paper PDF attached.
6. Line up 5 to 10 friends who use Claude Code to try it and leave honest GitHub issues on day 1.

## Show HN (post Tuesday to Thursday, 8 to 10am ET)

**Title:** Show HN: SafeYOLO – skip most AI-agent permission prompts, with a provable error cap

**Text:**

I got tired of choosing between approving 100 agent prompts a day and turning on YOLO mode. So I built
SafeYOLO, a small open-source layer for Claude Code (and any agent through a Python API) that answers
prompts for you, but only after it can prove, statistically, that at most α of its approvals are ones
you would have refused (α is your dial; default 2%).

How: a local model learns from your own yes/no answers. The threshold is set with Learn-then-Test, a
distribution-free method from the conformal prediction literature, on answers the model never trained
on. Once autopilot is on, a random 10% of actions still come to you as spot checks, which keeps the
calibration data unbiased and feeds a drift detector that switches autopilot off if things change.
Anything irreversible or outward-facing (push, deploy, delete outside the project, secrets, sending
email or money) always comes to you, and every file change is snapshotted so `safeyolo undo` works.

On 2,497 distinct human-labeled agent actions (ASSEBench + R-Judge) at a realistic 7% risky mix, it skips 82%
of prompts at α = 5% with 2.9% wrong approvals. The naive way to pick a threshold misses its own
target in about 45% of runs; SafeYOLO's stays inside its 10% budget. `safeyolo demo` replays it in 20
seconds.

Limits I'd love feedback on: the guarantee assumes new prompts look like old ones (the drift guard
helps but has a detection delay), the shipped prior is not trained on coding sessions, and the rules
are a parser, not a sandbox. Paper and every number are reproducible from the repo.

## X / Twitter thread

1. AI agents ask permission all day. One report says people approve 93% of the prompts. So they
   turn on YOLO mode, and that's how agents delete inboxes. I built a third option: SafeYOLO. 🧵
2. SafeYOLO answers your agent's prompts for you, but only after it can *prove* at most α of its
   approvals are ones you'd refuse. α is your dial. Default: 2%.
3. 1,500 agent actions drawn from 741 real human-labeled ones, 7% risky:
   Ask every time: 1,500 prompts.
   YOLO: 104 risky actions run.
   SafeYOLO: 394 prompts, 13 risky auto-approvals.
   (video)
4. The trick isn't the model. It's the threshold. Picking it "where it looks fine" breaks its
   promise ~45% of the time. SafeYOLO uses Learn-then-Test (conformal risk control) and stays inside
   its 10% budget.
5. It keeps itself honest: 1 in 10 actions stays a spot check, and a CUSUM e-detector turns autopilot
   off when your project or standards change.
6. Pushes, deploys, deletes outside the repo, secrets, `curl | sh`, sending email or money: always
   yours to decide. Everything else gets a snapshot first. `safeyolo undo` puts your files back.
7. Open source, zero dependencies, 0.1 ms per decision, nothing leaves your machine.
   `safeyolo demo` in 20 seconds. Repo + paper in the reply.

## LinkedIn (student research framing)

AI agents ask permission constantly.
People say yes to almost all of it.
So they switch the prompts off, and the agent deletes something important.

I wanted a third option, so I built one as a research project: SafeYOLO.

It answers an agent's permission prompts for you, but only after it proves, with a statistical
guarantee, that at most 2% of its approvals are ones you would have refused.

On 1,500 agent actions drawn from real, human-labeled data:
→ Asking every time: 1,500 prompts
→ No prompts at all: 104 risky actions run unchecked
→ SafeYOLO: 394 prompts, 13 risky approvals

The hard part was not the model. It was proving when to trust it.
The obvious way to set the threshold broke its own promise in about 45% of my test runs.

The method comes from conformal risk control, the same math I used for latency guarantees in my
LLM serving project, Pacer. Applied Math turned out to be the most practical part of the stack.

Open source, paper included. Link in the first comment.

(Applied Math + CS, USF)

## Realistic expectations

There is no honest way to get 100k stars in 10 days. A strong Show HN plus a thread that gets picked
up by a few larger accounts typically brings 1k to 5k stars in the first month; what compounds after
that is integrations (OpenClaw, Codex, Cursor adapters), so the roadmap item with the highest reach is
native adapters for the biggest agents. Answer every issue in the first week.
