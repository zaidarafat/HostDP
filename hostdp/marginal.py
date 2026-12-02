"""HostDP-Tree: a marginal-based generator with host-level differential privacy.

A Chow-Liu tree over discretised attributes. Everything that shapes the model
but would otherwise read private data is taken from PUBLIC data:
  * bin edges of every continuous column (quantiles of public data, signed log),
  * the tree structure (maximum spanning tree of public mutual information).
Only the d-1 two-way contingency tables along the tree edges are measured on
private data, each with the Gaussian mechanism.

Privacy unit = internal host. After contribution bounding each host owns at most
K flows; adding or removing a host changes one 2-way table by at most K in L2
norm (its K flows fall into at most K cells, one count each), so each table gets
noise N(0, (sigma_mult * K)^2). The d-1 tables compose (RDP), calibrated to the
target (eps, delta). Sampling (root marginal, then child | parent conditionals
from the noisy tables, then a value within the bin) is post-processing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .accountant import ORDERS, rdp_gaussian
from .data import CONTINUOUS, DISCRETE
from opacus.accountants.analysis.rdp import get_privacy_spent


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _sexp(y):
    return np.sign(y) * np.expm1(np.abs(y))


def calibrate_tables(eps: float, delta: float, n_tables: int) -> float:
    lo, hi = 1e-2, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        e = get_privacy_spent(orders=ORDERS, rdp=n_tables * rdp_gaussian(mid), delta=delta)[0]
        lo, hi = (mid, hi) if e > eps else (lo, mid)
    return float(hi)


class HostDPTree:
    def __init__(self, epsilon: float = 1.0, delta: float | None = None, flows_per_host: int = 32,
                 n_bins: int = 16, seed: int = 0, label: str = "BENIGN", prior: float = 0.0):
        self.eps, self.delta, self.K, self.nb, self.seed, self.label = epsilon, delta, flows_per_host, n_bins, seed, label
        self.rng = np.random.default_rng(seed)
        self.prior = prior  # public-prior strength, in multiples of the noise std per cell
        self.cols = CONTINUOUS + DISCRETE

    # ------------------------------------------------------------ public side
    def _fit_public(self, pub: pd.DataFrame):
        self.edges, self.cats, self.bin_values = {}, {}, {}
        for c in CONTINUOUS:
            z = _slog(pub[c].astype(float).values)
            q = np.unique(np.quantile(z, np.linspace(0, 1, self.nb + 1)))
            if len(q) < 2:
                q = np.array([z.min() - 1, z.max() + 1])
            self.edges[c] = q
            # pool of public values per bin, used to decode a bin to a value
            b = self._bin_cont(c, pub[c].astype(float).values)
            self.bin_values[c] = {k: z[b == k] for k in range(len(q) - 1)}
        for c in DISCRETE:
            self.cats[c] = sorted(pub[c].astype(str).unique().tolist()) + ["__other__"]
        P = self._encode(pub)
        self.P_pub = P
        d = len(self.cols)
        mi = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                mi[i, j] = mi[j, i] = self._mi(P[:, i], P[:, j], self.card[i], self.card[j])
        # maximum spanning tree (Prim), rooted at column 0
        in_tree, parent = {0}, {0: None}
        while len(in_tree) < d:
            best = max(((i, j) for i in in_tree for j in range(d) if j not in in_tree), key=lambda e: mi[e])
            parent[best[1]] = best[0]
            in_tree.add(best[1])
        self.parent = parent
        self.order = self._topo()

    def _bin_cont(self, c, x):
        e = self.edges[c]
        return np.clip(np.searchsorted(e, _slog(x), side="right") - 1, 0, len(e) - 2)

    def _encode(self, df):
        out = []
        self.card = []
        for c in CONTINUOUS:
            out.append(self._bin_cont(c, df[c].astype(float).values))
            self.card.append(len(self.edges[c]) - 1)
        for c in DISCRETE:
            m = {v: i for i, v in enumerate(self.cats[c])}
            out.append(df[c].astype(str).map(lambda v: m.get(v, len(m) - 1)).values)
            self.card.append(len(self.cats[c]))
        return np.stack(out, 1).astype(int)

    @staticmethod
    def _mi(a, b, ka, kb):
        t = np.zeros((ka, kb))
        np.add.at(t, (a, b), 1)
        p = t / t.sum()
        pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        return float((p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum())

    def _topo(self):
        order, frontier = [0], [0]
        while frontier:
            nxt = [j for j, p in self.parent.items() if p in frontier]
            order += nxt
            frontier = nxt
        return order

    # ----------------------------------------------------------- private side
    def fit(self, private_df: pd.DataFrame, public_df: pd.DataFrame):
        self._fit_public(public_df)
        df = (private_df.sample(frac=1.0, random_state=self.seed).groupby("host", group_keys=False)
                        .head(self.K).reset_index(drop=True))
        n_hosts = df["host"].nunique()
        delta = self.delta or 1.0 / (10 * n_hosts)
        X = self._encode(df)
        n_tables = len(self.cols) - 1
        self.sigma_mult = calibrate_tables(self.eps, delta, n_tables) if np.isfinite(self.eps) else 0.0
        s = self.sigma_mult * self.K
        self.tables = {}
        for j, p in self.parent.items():
            if p is None:
                continue
            t = np.zeros((self.card[p], self.card[j]))
            np.add.at(t, (X[:, p], X[:, j]), 1.0)
            if s > 0:
                t = t + self.rng.normal(0, s, size=t.shape)
            if not hasattr(self, "_raw_total"):
                self._raw_total = float(t.sum())  # unbiased noisy total (before clipping / prior)
            if self.prior > 0:
                # shrink toward the public joint (post-processing): add prior*s*cells pseudo-counts
                tp = np.zeros_like(t)
                np.add.at(tp, (self.P_pub[:, p], self.P_pub[:, j]), 1.0)
                tp /= tp.sum()
                t = t + self.prior * max(s, 1.0) * t.size * tp
            self.tables[j] = np.clip(t, 0, None)
        # noisy flow total, read off one noisy table (post-processing, no extra budget)
        self.noisy_total = float(max(1.0, self._raw_total))
        self.privacy_report = {"unit": "host", "model": "chow-liu tree", "n_hosts": int(n_hosts), "K": self.K,
                               "n_tables": n_tables, "sigma_mult": self.sigma_mult, "delta": delta, "eps": self.eps,
                               "noise_std_per_cell": s, "n_flows": int(len(df))}
        return self

    def sample(self, n: int) -> pd.DataFrame:
        d = len(self.cols)
        Z = np.zeros((n, d), int)
        root = self.order[0]
        child0 = next(j for j, p in self.parent.items() if p == root)
        pr = self.tables[child0].sum(1) + 1e-9
        Z[:, root] = self.rng.choice(len(pr), size=n, p=pr / pr.sum())
        for j in self.order[1:]:
            p = self.parent[j]
            t = self.tables[j] + 1e-9
            cond = t / t.sum(1, keepdims=True)
            u = self.rng.random(n)
            cdf = np.cumsum(cond[Z[:, p]], axis=1)
            Z[:, j] = np.minimum((u[:, None] > cdf).sum(1), self.card[j] - 1)
        out = {}
        for i, c in enumerate(CONTINUOUS):
            vals = np.empty(n)
            for k in np.unique(Z[:, i]):
                m = Z[:, i] == k
                pool = self.bin_values[c].get(k)
                if pool is not None and len(pool):
                    vals[m] = self.rng.choice(pool, size=m.sum())
                else:
                    e = self.edges[c]
                    vals[m] = self.rng.uniform(e[k], e[k + 1], size=m.sum())
            out[c] = _sexp(vals)
        for i, c in enumerate(DISCRETE):
            cats = self.cats[c]
            v = np.array(cats, dtype=object)[Z[:, len(CONTINUOUS) + i]]
            v[v == "__other__"] = cats[0]
            out[c] = v
        df = pd.DataFrame(out)
        df["label"] = self.label
        return df
