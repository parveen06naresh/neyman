"""SafeYOLO: certified autopilot for AI agents.

    from safeyolo import SafeYOLO, Action
    ab = SafeYOLO()
    d = ab.decide(Action("Bash", {"command": "npm test"}))
    if d.allowed: run_it()
    else: ok = ask_human(d.reason); ab.record(d.key, ok)
"""
__version__ = "0.1.0"

from .actions import Action  # noqa: E402
from .engine import Decision, SafeYOLO  # noqa: E402

__all__ = ["Action", "SafeYOLO", "Decision", "__version__"]
