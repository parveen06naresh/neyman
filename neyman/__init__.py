"""Neyman: certified autopilot for AI agents.

    from neyman import Neyman, Action
    ab = Neyman()
    d = ab.decide(Action("Bash", {"command": "npm test"}))
    if d.allowed: run_it()
    else: ok = ask_human(d.reason); ab.record(d.key, ok)
"""
__version__ = "0.1.0"

from .actions import Action  # noqa: E402
from .engine import Decision, Neyman  # noqa: E402

__all__ = ["Action", "Neyman", "Decision", "__version__"]
