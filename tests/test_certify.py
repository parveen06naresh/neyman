import random

from safeyolo.certify import certify, clopper_pearson_upper, min_n, pvalue
from safeyolo.drift import DriftGuard


def test_min_n_matches_formula():
    assert min_n(0.01, 0.1) == 230
    assert min_n(0.05, 0.1) == 45
    assert (1 - 0.05) ** min_n(0.05, 0.1) <= 0.1 < (1 - 0.05) ** (min_n(0.05, 0.1) - 1)


def test_pvalue_and_bound():
    assert pvalue(0, 45, 0.05) <= 0.1
    assert pvalue(5, 45, 0.05) > 0.5
    ub = clopper_pearson_upper(2, 200, 0.1)
    assert 0.01 < ub < 0.05


def test_cold_start_never_certifies():
    c = certify([0.1] * 20, [0] * 20, alpha=0.05, delta=0.1)
    assert not c.active and c.needed == 25


def test_bad_scorer_is_safe():
    rng = random.Random(0)
    scores = [rng.random() for _ in range(2000)]
    labels = [int(rng.random() < 0.3) for _ in scores]  # scores carry no information
    assert not certify(scores, labels, alpha=0.05, delta=0.1).active


def test_guarantee_holds_in_simulation():
    """A synthetic world where the true false-approval rate of any threshold is known."""
    rng = random.Random(1)

    def draw(n):
        xs = [rng.random() for _ in range(n)]
        return xs, [int(rng.random() < 0.005 + 0.5 * x * x) for x in xs]  # risk grows with score

    def true_far(t):  # integral of p(x) over [0, t] / t
        return 0.005 + 0.5 * t * t / 3

    violations, active = 0, 0
    for _ in range(300):
        s, y = draw(1000)
        c = certify(s, y, alpha=0.05, delta=0.1)
        if c.active:
            active += 1
            violations += true_far(c.threshold) > 0.05
    assert active > 200
    assert violations / 300 <= 0.1 + 0.05  # P(violation) <= delta, plus Monte Carlo slack


def test_drift_guard_quiet_then_fires():
    rng = random.Random(2)
    g = DriftGuard(alpha=0.05, delta=0.05)
    assert not any(g.update(int(rng.random() < 0.03)) for _ in range(400))
    fired_at = next(i for i in range(1, 400) if g.update(int(rng.random() < 0.3)))
    assert fired_at < 60
