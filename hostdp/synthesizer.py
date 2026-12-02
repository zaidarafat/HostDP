"""HostDP-CTGAN: a conditional tabular GAN trained with group-level DP-SGD.

One class covers the three training regimes compared in the paper:
  privacy="none"   -> non-private conditional WGAN-GP (CTGAN-style generator)
  privacy="record" -> DP-SGD where every flow is its own group (record-level DP)
  privacy="host"   -> DP-SGD where every internal host is a group (host-level DP)

Leakage channels of stock CTGAN that are closed here:
  * the column transformer (Gaussian-mixture normalisation, one-hot vocab) is
    fitted on PUBLIC data only (or on data-independent bounds);
  * training-by-sampling class frequencies come from DP noisy counts;
  * the discriminator has no batch-norm, so per-group gradients are exact.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call, grad, vmap

from ctgan.data_transformer import DataTransformer
from ctgan.synthesizers.ctgan import Generator

from .accountant import calibrate, noisy_class_counts, total_epsilon
from .data import CONTINUOUS, DISCRETE, label_family

INT_COLS = ["fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "fwd_pkt_len_max", "bwd_pkt_len_max",
            "syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt", "init_fwd_win", "init_bwd_win",
            "flow_duration", "flow_iat_max"]
NONNEG = [c for c in CONTINUOUS if c not in ("init_fwd_win", "init_bwd_win")]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def sexp(y):
    return np.sign(y) * np.expm1(np.abs(y))


class Discriminator(nn.Module):
    def __init__(self, d_in, hidden=(256, 256)):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LeakyReLU(0.2)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass
class Config:
    privacy: str = "host"          # none | record | host
    epsilon: float = 4.0
    delta: float | None = None     # default 1/(10 * n_groups)
    count_share: float = 0.05      # share of eps spent on noisy class counts
    flows_per_host: int | None = 32  # contribution bound K (host mode)
    groups_per_batch: int = 16     # expected sampled groups per step
    epochs: float = 30.0           # expected passes over groups
    clip: float = 1.0
    lr_d: float = 2e-4
    lr_g: float = 2e-4
    gp_lambda: float = 10.0
    embedding_dim: int = 128
    gen_dims: tuple = (256, 256)
    disc_dims: tuple = (256, 256)
    nonprivate_batch: int = 500
    pretrain_epochs: int = 0       # on public data (0 = off)
    g_steps: int = 1               # generator steps per DP discriminator step (free: G never reads private data)
    balance_beta: float = 0.5      # 0 = noisy-count proportions, 1 = uniform over classes
    min_class_flows: float = 0.0   # classes whose noisy count < this are not generated
    max_public_fit_rows: int = 50000
    seed: int = 0
    device: str = "cpu"
    verbose: bool = True


class HostDPCTGAN:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.dev = torch.device(cfg.device)
        self.privacy_report = {}

    # ------------------------------------------------------------------ data
    def _features(self, df):
        x = df[CONTINUOUS + DISCRETE].copy()
        x[CONTINUOUS] = slog(x[CONTINUOUS].astype(float).values)
        return x

    def _fit_transformer(self, public_df: pd.DataFrame | None, private_df: pd.DataFrame):
        self.transformer = DataTransformer()
        if public_df is not None:
            src = public_df
            if len(src) > self.cfg.max_public_fit_rows:
                src = src.sample(self.cfg.max_public_fit_rows, random_state=self.cfg.seed)
            self._transformer_source = "public"
        else:
            if self.cfg.privacy != "none":
                raise ValueError("a DP run needs public data to fit the column transformer "
                                 "(fitting it on private data leaks)")
            src = private_df.sample(min(len(private_df), self.cfg.max_public_fit_rows), random_state=self.cfg.seed)
            self._transformer_source = "private (non-private run)"
        self.transformer.fit(self._features(src), discrete_columns=DISCRETE)
        self.d_data = self.transformer.output_dimensions

    def _encode(self, df):
        x = self._features(df)
        # unseen discrete values (vocab fitted on public data) -> most common public value
        for col_info in self.transformer._column_transform_info_list:
            if col_info.column_type == "discrete":
                c = col_info.column_name
                vocab = set(col_info.transform.dummies) if hasattr(col_info.transform, "dummies") else None
                if vocab is not None:
                    x.loc[~x[c].isin(vocab), c] = list(vocab)[0]
        return self.transformer.transform(x).astype(np.float32)

    # ------------------------------------------------------------- generator
    def _activate(self, data):
        out, st = [], 0
        for col in self.transformer.output_info_list:
            for span in col:
                ed = st + span.dim
                if span.activation_fn == "tanh":
                    out.append(torch.tanh(data[:, st:ed]))
                else:
                    out.append(nn.functional.gumbel_softmax(data[:, st:ed], tau=0.2))
                st = ed
        return torch.cat(out, dim=1)

    def _cond(self, idx):
        c = torch.zeros(len(idx), self.n_classes, device=self.dev)
        c[torch.arange(len(idx)), torch.as_tensor(idx, device=self.dev)] = 1.0
        return c

    def _gen(self, cls_idx):
        z = torch.randn(len(cls_idx), self.cfg.embedding_dim, device=self.dev)
        c = self._cond(cls_idx)
        return self._activate(self.G(torch.cat([z, c], 1))), c

    def _build(self):
        self.G = Generator(self.cfg.embedding_dim + self.n_classes, self.cfg.gen_dims, self.d_data).to(self.dev)
        self.D = Discriminator(self.d_data + self.n_classes, self.cfg.disc_dims).to(self.dev)
        self.optG = torch.optim.Adam(self.G.parameters(), lr=self.cfg.lr_g, betas=(0.5, 0.9))
        self.optD = torch.optim.Adam(self.D.parameters(), lr=self.cfg.lr_d, betas=(0.5, 0.9))

    # ----------------------------------------------------------- losses
    def _group_loss(self, params, xr, cr, xf, mask, alpha):
        """WGAN-GP critic loss for one group (rows padded to K, `mask` marks real rows)."""
        def D(p, x, c):
            return functional_call(self.D, p, (torch.cat([x, c], -1),)).squeeze(-1)
        n = mask.sum().clamp(min=1.0)
        dr = D(params, xr, cr)
        df = D(params, xf, cr)
        xh = alpha * xr + (1 - alpha) * xf
        gx = grad(lambda z: D(params, z, cr).sum())(xh)
        gp = (gx.norm(dim=-1) - 1.0) ** 2
        return ((-dr + df + self.cfg.gp_lambda * gp) * mask).sum() / n

    def _gen_step(self, bs):
        idx = self.rng.choice(self.n_classes, size=bs, p=self.train_class_p)
        xf, c = self._gen(idx)
        lossG = -self.D(torch.cat([xf, c], 1)).mean()
        self.optG.zero_grad(set_to_none=True)
        lossG.backward()
        self.optG.step()
        return float(lossG.detach())

    def _nonprivate_epochs(self, X, y, epochs, bs):
        n = len(X)
        Xt, yt = torch.as_tensor(X, device=self.dev), torch.as_tensor(y, device=self.dev)
        steps = max(1, int(epochs * n / bs))
        for s in range(steps):
            i = torch.as_tensor(self.rng.integers(0, n, bs), device=self.dev)
            xr, cr = Xt[i], self._cond(yt[i].cpu().numpy())
            with torch.no_grad():
                xf, _ = self._gen(yt[i].cpu().numpy())
            a = torch.rand(bs, 1, device=self.dev)
            xh = (a * xr + (1 - a) * xf).requires_grad_(True)
            dh = self.D(torch.cat([xh, cr], 1))
            g = torch.autograd.grad(dh.sum(), xh, create_graph=True)[0]
            lossD = (-self.D(torch.cat([xr, cr], 1)).mean() + self.D(torch.cat([xf, cr], 1)).mean()
                     + self.cfg.gp_lambda * ((g.norm(dim=1) - 1) ** 2).mean())
            self.optD.zero_grad(set_to_none=True)
            lossD.backward()
            self.optD.step()
            lg = self._gen_step(bs)
            if self.cfg.verbose and (s % max(1, steps // 10) == 0):
                print(f"  [non-private] step {s}/{steps} lossD={float(lossD):.3f} lossG={lg:.3f}")

    # ----------------------------------------------------------- public map
    def _map_public_labels(self, public_labels):
        """Map public labels to private class indices via attack family and token overlap."""
        fam_priv = {c: label_family(c) for c in self.classes}
        out = []
        for l in public_labels:
            f = label_family(l)
            cands = [i for i, c in enumerate(self.classes) if fam_priv[c] == f]
            if not cands:
                out.append(-1)
                continue
            tok = set(str(l).lower().replace("-", " ").split())
            best = max(cands, key=lambda i: len(tok & set(self.classes[i].lower().replace("-", " ").split())))
            out.append(best)
        return np.array(out)

    # ------------------------------------------------------------------ fit
    def fit(self, private_df: pd.DataFrame, public_df: pd.DataFrame | None = None, classes: list | None = None):
        cfg = self.cfg
        t0 = time.time()
        self.classes = list(classes) if classes is not None else sorted(private_df["label"].unique())
        self.n_classes = len(self.classes)
        cidx = {c: i for i, c in enumerate(self.classes)}
        df = private_df[private_df["label"].isin(cidx)].reset_index(drop=True)

        # groups
        if cfg.privacy == "host":
            if cfg.flows_per_host is not None:
                df = (df.sample(frac=1.0, random_state=cfg.seed).groupby("host", group_keys=False)
                        .head(cfg.flows_per_host).reset_index(drop=True))
            groups = df.groupby("host").indices
            K = max(len(v) for v in groups.values())
        elif cfg.privacy == "record":
            groups = {i: np.array([i]) for i in range(len(df))}
            K = 1
        else:
            groups, K = None, None
        self.K = K

        self._fit_transformer(public_df, df)
        X = self._encode(df)
        y = df["label"].map(cidx).values
        self._build()

        # privacy calibration
        if cfg.privacy != "none":
            N = len(groups)
            q = min(1.0, cfg.groups_per_batch / N)
            steps = int(math.ceil(cfg.epochs / q))
            delta = cfg.delta or 1.0 / (10 * N)
            cal = calibrate(cfg.epsilon, delta, q, steps, cfg.count_share)
            counts = noisy_class_counts(df["label"].values, self.classes, K, cal["sigma_counts"], self.rng)
            self.privacy_report = {"unit": cfg.privacy, "n_groups": N, "K": K, "q": q, "steps": steps,
                                   "delta": delta, **cal, "transformer_fit_on": self._transformer_source}
        else:
            counts = np.bincount(y, minlength=self.n_classes).astype(float)
            self.privacy_report = {"unit": "none", "eps": float("inf"), "transformer_fit_on": self._transformer_source}
        self.noisy_counts = counts
        p = counts / counts.sum() if counts.sum() > 0 else np.full(self.n_classes, 1 / self.n_classes)
        self.train_class_p = np.where(p > 0, p, 0)
        self.train_class_p = self.train_class_p / self.train_class_p.sum()

        # public pretraining (non-private, public data only)
        if public_df is not None and cfg.pretrain_epochs > 0:
            pm = self._map_public_labels(public_df["label"].values)
            pub = public_df[pm >= 0]
            if len(pub):
                if self.cfg.verbose:
                    print(f"pretraining on {len(pub)} public flows")
                self._nonprivate_epochs(self._encode(pub), pm[pm >= 0], cfg.pretrain_epochs, cfg.nonprivate_batch)
                self.privacy_report["pretrain_rows"] = int(len(pub))

        if cfg.privacy == "none":
            self._nonprivate_epochs(X, y, cfg.epochs, cfg.nonprivate_batch)
        else:
            self._dp_train(X, y, groups, K)
        self.privacy_report["train_seconds"] = round(time.time() - t0, 1)
        return self

    def _dp_train(self, X, y, groups, K):
        cfg, rep = self.cfg, self.privacy_report
        N, q, steps, sigma = rep["n_groups"], rep["q"], rep["steps"], rep["sigma"]
        keys = list(groups.keys())
        d = X.shape[1]
        # padded tensors per group (built once)
        Xg = np.zeros((N, K, d), np.float32)
        Yg = np.zeros((N, K), np.int64)
        Mg = np.zeros((N, K), np.float32)
        for j, k in enumerate(keys):
            ix = groups[k]
            Xg[j, :len(ix)] = X[ix]
            Yg[j, :len(ix)] = y[ix]
            Mg[j, :len(ix)] = 1.0
        Xg, Yg, Mg = (torch.as_tensor(a, device=self.dev) for a in (Xg, Yg, Mg))
        names = [n for n, _ in self.D.named_parameters()]
        per_group_grad = vmap(grad(self._group_loss), in_dims=(None, 0, 0, 0, 0, 0))
        for s in range(steps):
            sel = np.nonzero(self.rng.random(N) < q)[0]
            params = {n: p.detach() for n, p in self.D.named_parameters()}
            summed = {n: torch.zeros_like(p) for n, p in params.items()}
            if len(sel):
                sel_t = torch.as_tensor(sel, device=self.dev)
                xr, yr, m = Xg[sel_t], Yg[sel_t], Mg[sel_t]
                cr = nn.functional.one_hot(yr, self.n_classes).float()
                with torch.no_grad():
                    xf, _ = self._gen(yr.reshape(-1).cpu().numpy())
                xf = xf.reshape(len(sel), K, d)
                alpha = torch.rand(len(sel), K, 1, device=self.dev)
                for chunk in torch.split(torch.arange(len(sel), device=self.dev), 64):
                    g = per_group_grad(params, xr[chunk], cr[chunk], xf[chunk], m[chunk], alpha[chunk])
                    norms = torch.sqrt(sum((g[n].reshape(len(chunk), -1) ** 2).sum(1) for n in names))
                    scale = (cfg.clip / (norms + 1e-12)).clamp(max=1.0)
                    for n in names:
                        summed[n] += (g[n] * scale.view(-1, *[1] * (g[n].dim() - 1))).sum(0)
            denom = q * N
            for n, p in self.D.named_parameters():
                noise = torch.randn_like(p) * sigma * cfg.clip
                p.grad = (summed[n] + noise) / denom
            self.optD.step()
            for _ in range(cfg.g_steps):
                lg = self._gen_step(max(64, int(q * N * K)))
            if cfg.verbose and (s % max(1, steps // 10) == 0):
                print(f"  [{cfg.privacy}-DP] step {s}/{steps} sampled={len(sel)} lossG={lg:.3f}")
        # sanity: recompute eps from the realised config
        rep["eps_check"] = total_epsilon(q, sigma, steps, rep["sigma_counts"], rep["delta"])[0]

    # --------------------------------------------------------------- sample
    def sample_class_proportions(self):
        c = np.where(self.noisy_counts >= self.cfg.min_class_flows, self.noisy_counts, 0.0)
        p = c / c.sum()
        live = p > 0
        u = live / live.sum()
        b = self.cfg.balance_beta
        return (1 - b) * p + b * u

    @torch.no_grad()
    def sample(self, n: int, proportions: np.ndarray | None = None) -> pd.DataFrame:
        p = self.sample_class_proportions() if proportions is None else proportions
        idx = self.rng.choice(self.n_classes, size=n, p=p)
        self.G.eval()
        outs = []
        for ch in np.array_split(idx, max(1, n // 5000)):
            xf, _ = self._gen(ch)
            outs.append(xf.cpu().numpy())
        self.G.train()
        raw = self.transformer.inverse_transform(np.concatenate(outs))
        raw[CONTINUOUS] = sexp(raw[CONTINUOUS].astype(float).values)
        for c in NONNEG:
            raw[c] = raw[c].clip(lower=0)
        for c in INT_COLS:
            raw[c] = raw[c].round()
        raw["label"] = [self.classes[i] for i in idx]
        return raw.reset_index(drop=True)


class HybridDP:
    """Benign traffic under host-level DP, attack traffic under record-level DP.

    The two mechanisms read disjoint parts of the data (benign flows vs attack
    flows). Under the neighbouring relation "remove one internal host's benign
    flows, or one attack flow", any neighbour pair differs in exactly one part,
    so by parallel composition the release is (max(eps_b, eps_a), max(delta))-DP.
    Rationale: data owners hesitate to share their users' benign traffic;
    attack traces (red-team / IOCs) are routinely shared and attack classes are
    concentrated on 1-10 victim hosts, so host-level DP would erase them.
    """

    def __init__(self, cfg: Config, benign_label: str = "BENIGN", attack_cfg: dict | None = None,
                 benign_model: str = "ctgan", tree_cfg: dict | None = None, attack_prefit=None):
        """benign_model: "ctgan" (HostDP-CTGAN), "tree" (HostDP-Tree, marginal-based) or
        "public" (no private benign data: resample public benign flows; a proxy baseline)."""
        from dataclasses import replace
        self.cfg, self.benign_label, self.benign_model = cfg, benign_label, benign_model
        self.tree_cfg = tree_cfg or {"n_bins": 6, "prior": 0.5}
        self.attack_prefit = attack_prefit  # reuse an already-trained record-DP attack model (same eps/seed/data)
        self.cfg_b = replace(cfg, privacy="host")
        self.cfg_a = replace(cfg, privacy="record", **(attack_cfg or {"groups_per_batch": 256}))
        self.rng = np.random.default_rng(cfg.seed)

    def fit(self, private_df, public_df=None, classes=None):
        self.classes = list(classes) if classes is not None else sorted(private_df["label"].unique())
        att = [c for c in self.classes if c != self.benign_label]
        pub_b = pub_a = None
        if public_df is not None:
            isb = public_df["label"].map(label_family) == "Benign"
            pub_b, pub_a = public_df[isb], public_df
        priv_b = private_df[private_df["label"] == self.benign_label]
        self.ma = self.attack_prefit or HostDPCTGAN(self.cfg_a).fit(private_df[private_df["label"].isin(att)], pub_a, classes=att)
        if self.benign_model == "ctgan":
            self.mb = HostDPCTGAN(self.cfg_b).fit(priv_b, pub_b, classes=[self.benign_label])
            nb, rep_b = self.mb.noisy_counts[0], self.mb.privacy_report
        elif self.benign_model == "tree":
            from .marginal import HostDPTree
            self.mb = HostDPTree(epsilon=self.cfg.epsilon, delta=self.cfg.delta, flows_per_host=self.cfg.flows_per_host,
                                 seed=self.cfg.seed, label=self.benign_label, **self.tree_cfg).fit(priv_b, pub_b)
            nb, rep_b = self.mb.noisy_total, self.mb.privacy_report
        elif self.benign_model == "public":
            pb = pub_b.copy()
            pb["label"] = self.benign_label
            self.mb = _Resampler(pb, self.cfg.seed)
            # benign share taken from public data only; private benign data is not read
            share = float(isb.mean())
            nb = self.ma.noisy_counts.sum() * share / max(1e-9, 1 - share)
            rep_b = {"unit": "none (public proxy)", "eps": 0.0}
        else:
            raise ValueError(self.benign_model)
        self.noisy_counts = np.array([nb if c == self.benign_label
                                      else self.ma.noisy_counts[att.index(c)] for c in self.classes])
        self.privacy_report = {"unit": "hybrid", "benign_model": self.benign_model, "benign": rep_b,
                               "attack": self.ma.privacy_report, "eps": max(rep_b["eps"], self.ma.privacy_report["eps"])}
        return self

    def sample(self, n):
        c = np.where(self.noisy_counts >= self.cfg.min_class_flows, self.noisy_counts, 0.0)
        p = c / c.sum()
        live = p > 0
        p = (1 - self.cfg.balance_beta) * p + self.cfg.balance_beta * live / live.sum()
        cnt = self.rng.multinomial(n, p)
        nb = int(cnt[self.classes.index(self.benign_label)])
        att = [c for c in self.classes if c != self.benign_label]
        pa = np.array([cnt[self.classes.index(c)] for c in att], float)
        parts = [self.mb.sample(nb)] if nb else []
        if pa.sum() > 0:
            parts.append(self.ma.sample(int(pa.sum()), proportions=pa / pa.sum()))
        return pd.concat(parts, ignore_index=True)


class _Resampler:
    def __init__(self, df, seed):
        self.df, self.rng = df.reset_index(drop=True), np.random.default_rng(seed)

    def sample(self, n):
        return self.df.iloc[self.rng.integers(0, len(self.df), n)].reset_index(drop=True)
