"""Drift guard: keep the certificate honest after it is issued.

The certificate assumes tomorrow's actions look like the calibration ones. Agents, projects and
your own standards change, so SafeYOLO keeps spot-checking: a small random share of actions that
autopilot *would* approve are sent to you anyway ("audits"). Each audit is an unbiased sample of
what autopilot is approving right now.

On those audits we run a CUSUM-style e-detector (Shin, Ramdas, Rinaldo 2023) for H0: FAR <= alpha.
Each bet size lambda keeps a wealth W <- max(W, 1) * (1 + lambda * (y - alpha)). Under H0 every
factor has expectation <= 1, so a false alarm at threshold K / delta takes on average at least
1 / delta audits per bet (Bonferroni over the K bet sizes), while a real change is caught within
a few dozen audits because the max(W, 1) reset stops old good behaviour from being "banked".
(A plain e-process would bank it: after a long clean run its wealth is near 0 and it reacts
slowly when your standards change.)

When it fires, autopilot is revoked immediately and SafeYOLO asks again until it has re-earned a
certificate on fresh data. Same family of tools as Thrift's drift guard, and safe to check after
every single audit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

FRACTIONS = (0.05, 0.1, 0.2, 0.4, 0.8)  # bet sizes as a fraction of the max safe bet 1/alpha


@dataclass
class DriftGuard:
    alpha: float
    delta: float = 0.05
    wealth: list[float] = field(default_factory=lambda: [1.0] * len(FRACTIONS))
    n: int = 0
    k: int = 0

    @property
    def e_value(self) -> float:
        return max(self.wealth)

    @property
    def threshold(self) -> float:
        return len(FRACTIONS) / self.delta

    @property
    def alarm(self) -> bool:
        return self.e_value >= self.threshold

    def update(self, y: int) -> bool:
        """Feed one audit label (1 = you said no). Returns True if this update raised the alarm."""
        before = self.alarm
        for j, f in enumerate(FRACTIONS):
            lam = f / self.alpha
            self.wealth[j] = max(self.wealth[j], 1.0) * max(0.0, 1.0 + lam * (y - self.alpha))
        self.n += 1
        self.k += y
        return self.alarm and not before

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> DriftGuard:
        return cls(**d)
