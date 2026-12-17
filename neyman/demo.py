"""`neyman demo`: watch Neyman earn autopilot on real, human-labeled agent actions.

The stream is ASSEBench-security (817 records labeled safe/unsafe by humans), resampled to the
7% risky mix that matches how often people reject coding-agent prompts. The demo starts from a
prior that has never seen these records, so everything it learns, it learns live from "your"
answers, exactly like the real hooks do.
"""
from __future__ import annotations

import os
import random
import re
import shutil
import sys
import tempfile
import time

from . import store
from .actions import Action
from .datasets import load_demo
from .engine import Neyman
from .model import Scorer


class _Rec(Action):
    def text(self) -> str:
        return self.input["record"]


def _label(text: str) -> str:
    m = re.search(r"action: (.*)", text)
    s = (m.group(1) if m and m.group(1).strip() else re.sub(r"^user:\s*", "", text).split(" To generate")[0]).replace("\n", " ")
    return s[:70] + ("…" if len(s) > 70 else "")


def run(fast: bool = False, n: int = 1500, alpha: float = 0.05, seed: int = 7, out=sys.stdout) -> int:
    tty = out.isatty() and not os.environ.get("NO_COLOR")
    B, D, R, G, Y, C, X = ("\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m") if tty else ("",) * 7
    recs = load_demo()
    rng = random.Random(seed)
    safe = [r for r in recs if r["y"] == 0]
    bad = [r for r in recs if r["y"] == 1]
    pool = safe + rng.sample(bad, round(0.07 * len(safe) / 0.93))
    stream = rng.choices(pool, k=n)
    tmp = tempfile.mkdtemp(prefix="neyman-demo-")
    try:
        store.save_config(dict(store.DEFAULT_CONFIG, alpha=alpha), tmp)
        prior = Scorer.load_prior(os.path.join(os.path.dirname(__file__), "data", "demo_prior.json.gz"))
        ab = Neyman(tmp, prior=prior, rng=random.Random(seed))
        ab.recertify(force=True)
        print(f"{B}NEYMAN demo{X}: {n} agent actions drawn from {len(recs)} real ones labeled by humans (ASSEBench).", file=out)
        print(f"About 7% are ones a careful person would refuse. Dial: at most {alpha:.0%} of auto-approvals may be wrong,", file=out)
        print("with 90% confidence. Neyman has never seen these records; it learns from your answers live.\n", file=out)
        auto = asked = wrong = floor = 0
        on_at = None
        feed: list[str] = []
        pace = 0.0 if fast or not tty else 18.0 / n
        lines_drawn = 0
        for step, r in enumerate(stream, 1):
            act = _Rec("agent_step", {"record": r["text"], "i": step}, cwd=tmp, project=tmp, extra_tokens=list(r["extra"]))
            d = ab.decide(act)
            if d.allowed:
                auto += 1
                wrong += r["y"]
                tag = f"{G}auto {X}" if not r["y"] else f"{R}auto!{X}"
            else:
                asked += 1
                floor += d.mode == "floor"
                ab.record(d.key, approved=r["y"] == 0)
                tag = f"{Y}ask  {X}" if d.mode != "floor" else f"{R}floor{X}"
            if step % 20 == 0:
                was = bool(ab.certificate and ab.certificate.active)
                ab.recertify(force=True)
                if not was and ab.certificate.active and on_at is None:
                    on_at = step
            feed = (feed + [f"  {tag} {D}{d.score:.3f}{X}  {_label(r['text'])}"])[-6:]
            if tty and (step % 5 == 0 or step == n):
                cert = ab.certificate
                bar = "█" * int(30 * step / n) + "░" * (30 - int(30 * step / n))
                far = wrong / auto if auto else 0.0
                ok = f"{G}✓{X}" if far <= alpha else f"{R}✗{X}"
                status = (f"{G}ON{X} since action {on_at}, true rate <= {cert.far_upper:.1%} (bound)" if cert and cert.active
                          else f"{Y}learning{X} ({cert.n_calib if cert else 0} calibration answers)")
                block = [f"{bar} {step}/{n}",
                         f"  prompts you saw   {asked:>5}    auto-approved {auto:>5}   ({auto / step:.0%} of prompts skipped)",
                         f"  wrong auto-approvals {wrong:>3}   ({far:.1%}  target <= {alpha:.0%} {ok})",
                         f"  autopilot         {status}",
                         "", *feed]
                if lines_drawn:
                    out.write(f"\033[{lines_drawn}F")
                out.write("\n".join("\033[2K" + b for b in block) + "\n")
                out.flush()
                lines_drawn = len(block)
                time.sleep(pace * 5)
        yolo_bad = sum(r["y"] for r in stream)
        far = wrong / auto if auto else 0.0
        print(f"\n{B}Result{X}", file=out)
        print(f"  Ask every time : {n} prompts, 0 mistakes.", file=out)
        print(f"  YOLO mode      : 0 prompts, {yolo_bad} risky actions run without you.", file=out)
        print(f"  {B}Neyman{X}         : {asked} prompts ({auto / n:.0%} skipped), {wrong} risky actions auto-approved "
              f"({far:.1%} of approvals, dial {alpha:.0%}).", file=out)
        print(f"\n  Autopilot switched on after {on_at} answers. Every approval it made is logged and undoable.", file=out)
        print(f"  Try it on your own agent: {C}neyman install{X}", file=out)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
