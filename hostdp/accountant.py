"""Privacy accounting for HostDP-CTGAN.

Two mechanisms touch private data, both at the level of an internal host:

1. Noisy class counts (Gaussian mechanism). Each host contributes at most K
   flows after contribution bounding, so the L2 sensitivity of the class
   count vector under add/remove-one-host is K (worst case: all its flows in
   one class). Noise std = sigma_c * K.
2. Discriminator training with host-level DP-SGD: each step Poisson-samples
   hosts with rate q, clips each host's *whole* gradient to norm C and adds
   N(0, sigma^2 C^2). This is the sampled Gaussian mechanism over hosts
   (McMahan et al., ICLR 2018), so the standard RDP analysis applies with
   q = expected sampled hosts / N_hosts.

The generator never reads private data, and sampling from it with class
proportions derived from the noisy counts is post-processing.

RDP of the two parts adds; conversion to (eps, delta) uses the bound of
Balle et al. (2020) as implemented in Opacus.
"""
from __future__ import annotations

import numpy as np
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [80, 128, 256, 512, 1024, 2048, 4096]


def rdp_gaussian(sigma_mult: float, orders=ORDERS) -> np.ndarray:
    """RDP of a Gaussian mechanism whose noise std is sigma_mult * sensitivity."""
    o = np.asarray(orders, dtype=float)
    return o / (2.0 * sigma_mult ** 2)


def total_epsilon(q: float, sigma: float, steps: int, sigma_counts: float | None, delta: float,
                  orders=ORDERS) -> tuple[float, float]:
    rdp = np.zeros(len(orders))
    if steps > 0 and sigma > 0:
        rdp = rdp + compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=orders)
    if sigma_counts is not None and sigma_counts > 0:
        rdp = rdp + rdp_gaussian(sigma_counts, orders)
    eps, best = get_privacy_spent(orders=orders, rdp=rdp, delta=delta)
    return float(eps), float(best)


def calibrate(target_eps: float, delta: float, q: float, steps: int, count_share: float = 0.05,
              orders=ORDERS) -> dict:
    """Find (sigma_counts, sigma) so that total eps ~= target_eps, with the
    count release using roughly `count_share` of the budget (by RDP mass at
    the optimal order, approximately) and training the rest.

    Strategy: first calibrate sigma_counts alone to count_share*target, then
    binary-search sigma so that the composition hits target_eps."""
    if not np.isfinite(target_eps):
        return {"sigma_counts": 0.0, "sigma": 0.0, "eps": float("inf")}
    eps_c = count_share * target_eps

    def eps_counts(sc):
        return total_epsilon(q, 0.0, 0, sc, delta, orders)[0]

    lo, hi = 1e-2, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if eps_counts(mid) > eps_c:
            lo = mid
        else:
            hi = mid
    sc = hi

    def eps_total(s):
        return total_epsilon(q, s, steps, sc, delta, orders)[0]

    if eps_total(1e4) > target_eps:
        raise ValueError("target eps unreachable with this count share; lower count_share")
    lo, hi = 1e-2, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if eps_total(mid) > target_eps:
            lo = mid
        else:
            hi = mid
    s = hi
    return {"sigma_counts": float(sc), "sigma": float(s), "eps": eps_total(s),
            "eps_counts_alone": eps_counts(sc)}


def noisy_class_counts(labels, classes, K: int, sigma_counts: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian mechanism on the class histogram. Sensitivity K (flows per host
    cap). Negative values are clipped (post-processing)."""
    counts = np.array([(np.asarray(labels) == c).sum() for c in classes], dtype=float)
    if sigma_counts > 0:
        counts = counts + rng.normal(0.0, sigma_counts * K, size=len(classes))
    return np.clip(counts, 0.0, None)
