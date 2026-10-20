"""Airbag: certified autopilot for AI agents.

    from airbag import Airbag, Action
    ab = Airbag()
    d = ab.decide(Action("Bash", {"command": "npm test"}))
    if d.allowed: run_it()
    else: ok = ask_human(d.reason); ab.record(d.key, ok)
"""
__version__ = "0.1.0"

from .actions import Action  # noqa: E402
from .engine import Airbag, Decision  # noqa: E402

__all__ = ["Action", "Airbag", "Decision", "__version__"]
