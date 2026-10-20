"""The certificate: pick the autopilot threshold with a statistical guarantee.

SafeYOLO auto-approves an action when its risk score is <= a threshold t. The quantity users care
about is the **false-approval rate**

    FAR(t) = P(you would have said no | SafeYOLO auto-approved it) = P(y = 1 | score <= t).

Given a calibration set of (score, y) pairs that the model was NOT trained on, Learn-then-Test
(Angelopoulos, Bates, Candes, Jordan, Lei 2021) picks t so that

    P( FAR(t_hat) <= alpha ) >= 1 - delta

over the draw of the calibration data, for any model and any data distribution, assuming new
actions are exchangeable with the calibration ones. Steps:

  1. Build a grid of thresholds from the scores alone (never the labels), from strict to loose.
  2. At each t, the calibration points with score <= t are i.i.d. draws from the conditional
     distribution, so k unsafe out of n gives an exact binomial p-value for H0: FAR(t) > alpha.
  3. Fixed-sequence testing: walk the grid while p <= delta; stop at the first failure. This
     controls the family-wise error at delta, so the last accepted t carries the guarantee.

The grid starts at the smallest n that could ever pass: (1 - alpha)^n <= delta, i.e. you need
about 230 approvals in a row at alpha = 1%, delta = 10%. That is the honest cold start: SafeYOLO
earns autonomy with evidence, and a bad scorer simply never earns it.

Pure Python (math.lgamma); used on the hook path.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


def log_binom_cdf(k: int, n: int, p: float) -> float:
    """log P(Binomial(n, p) <= k)."""
    if k < 0:
        return -math.inf
    if k >= n or p <= 0:
        return 0.0
    if p >= 1:
        return -math.inf
    lp, lq = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    terms = [base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return m + math.log(sum(math.exp(t - m) for t in terms))


def pvalue(k: int, n: int, alpha: float) -> float:
    """Exact p-value for H0: true rate > alpha, having seen k events in n trials."""
    if n == 0:
        return 1.0
    return min(1.0, math.exp(log_binom_cdf(k, n, alpha)))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) upper confidence bound on a binomial rate."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.exp(log_binom_cdf(k, n, mid)) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def min_n(alpha: float, delta: float) -> int:
    """Smallest calibration subset that can certify FAR <= alpha with zero mistakes."""
    return math.ceil(math.log(delta) / math.log1p(-alpha))


@dataclass
class Certificate:
    alpha: float
    delta: float
    threshold: float | None  # None = not certified: ask for everything
    n_calib: int  # uniform calibration labels used
    n_selected: int  # of those, how many fall under the threshold
    k_selected: int  # ...and how many of those you said no to
    far_upper: float  # (1 - delta) upper bound on the false-approval rate at the threshold
    approve_rate: float  # estimated share of eligible actions that autopilot will handle
    needed: int  # labels still needed before autopilot can switch on (0 when certified)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def active(self) -> bool:
        return self.threshold is not None


def certify(scores: list[float], labels: list[int], alpha: float = 0.01, delta: float = 0.1,
            grid: int = 60) -> Certificate:
    n = len(scores)
    need = min_n(alpha, delta)
    pairs = sorted(zip(scores, labels))
    if n < need:
        return Certificate(alpha, delta, None, n, 0, 0, 1.0, 0.0, need - n)
    # Grid indices (from scores only): from the `need`-th smallest score up to all of them.
    idx = sorted({need - 1 + round(j * (n - need) / max(grid - 1, 1)) for j in range(grid)})
    cum = [0]
    for _, y in pairs:
        cum.append(cum[-1] + y)
    best = None
    for i in idx:
        # include ties: every calibration point with score <= this threshold
        t = pairs[i][0]
        j = i
        while j + 1 < n and pairs[j + 1][0] == t:
            j += 1
        sel, k = j + 1, cum[j + 1]
        if pvalue(k, sel, alpha) <= delta:
            best = (t, sel, k)
        else:
            break
    if best is None:
        # Enough labels, but even the safest slice has too many "no"s for this alpha. Either the
        # scorer has not learned your habits yet or alpha is very strict. Rough hint only.
        return Certificate(alpha, delta, None, n, 0, 0, 1.0, 0.0, need)
    t, sel, k = best
    return Certificate(alpha, delta, t, n, sel, k, clopper_pearson_upper(k, sel, delta), sel / n, 0)
