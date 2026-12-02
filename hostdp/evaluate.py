"""Evaluation of synthetic flow data on the paper's three axes.

utility  : train-on-synthetic / test-on-real (TSTR), real baseline (TRTR),
           augmentation (real + synthetic); macro-F1, per-class recall,
           mean recall of minority classes.
fidelity : per-column Wasserstein-1, mean |correlation difference|, total
           variation of discrete columns, classifier two-sample test (C2ST)
           AUC, protocol-validity rate.
privacy  : record-level MIA (distance to closest synthetic record) and
           host-level MIA (reference traffic of a host from other days,
           scored by its distances to the synthetic set; TraceBleed-style
           threat model adapted to flow features). Reported as AUC and TPR
           at low FPR (Carlini et al., S&P 2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CONTINUOUS, DISCRETE

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class FeatureSpace:
    """Fixed numeric encoding shared by all evaluations of one experiment:
    signed-log continuous columns standardised on REAL data + one-hot discrete."""

    def __init__(self, real: pd.DataFrame):
        self.cats = {c: sorted(real[c].astype(str).unique()) for c in DISCRETE}
        z = slog(real[CONTINUOUS].astype(float).values)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-9

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        z = (slog(df[CONTINUOUS].astype(float).values) - self.mu) / self.sd
        oh = [np.stack([(df[c].astype(str) == v).values for v in vs], 1).astype(float) * 0.5
              for c, vs in self.cats.items()]
        return np.hstack([z] + oh).astype(np.float32)


# ------------------------------------------------------------------ utility
def _clf(name, seed):
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, class_weight="balanced_subsample")
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                             random_state=seed, n_jobs=-1) if XGBClassifier else HistGradientBoostingClassifier(random_state=seed)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=200, early_stopping=True, random_state=seed))
    raise ValueError(name)


def utility(train: pd.DataFrame, test: pd.DataFrame, fs: FeatureSpace, classes: list, minority: list,
            classifiers=("rf", "xgb", "mlp"), seed: int = 0) -> dict:
    """Train on `train` (synthetic, real or mixed), test on real `test`."""
    cmap = {c: i for i, c in enumerate(classes)}
    tr = train[train["label"].isin(cmap)]
    te = test[test["label"].isin(cmap)]
    Xtr, ytr = fs(tr), tr["label"].map(cmap).values
    Xte, yte = fs(te), te["label"].map(cmap).values
    present = np.unique(ytr)
    out = {}
    for name in classifiers:
        if len(present) < 2:
            pred = np.full(len(yte), present[0] if len(present) else 0)
        else:
            # remap to contiguous ids (XGBoost requirement), then back
            rm = {c: i for i, c in enumerate(present)}
            m = _clf(name, seed).fit(Xtr, np.vectorize(rm.get)(ytr))
            pred = present[m.predict(Xte)]
        rec = recall_score(yte, pred, labels=range(len(classes)), average=None, zero_division=0)
        per_class = {classes[i]: float(rec[i]) for i in range(len(classes)) if (yte == i).any()}
        out[name] = {
            "macro_f1": float(f1_score(yte, pred, labels=sorted(np.unique(yte)), average="macro", zero_division=0)),
            "recall": per_class,
            "minority_recall": float(np.mean([per_class[c] for c in minority if c in per_class])) if minority else None,
            "classes_missing_in_train": [classes[i] for i in range(len(classes)) if i not in set(ytr) and (yte == i).any()],
        }
    return out


# ----------------------------------------------------------------- fidelity
def validity(df: pd.DataFrame) -> dict:
    """Share of flows that satisfy simple protocol/arithmetic constraints."""
    tcp_flags = df[["syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt"]].sum(1)
    rules = {
        "udp_has_no_tcp_flags": ~((df["protocol"].astype(str) == "17") & (tcp_flags > 0)),
        "fwd_pkts_ge_1": df["fwd_pkts"] >= 1,
        "fwd_mean_le_max": df["fwd_pkt_len_mean"] <= df["fwd_pkt_len_max"] + 1e-6,
        "bwd_mean_le_max": df["bwd_pkt_len_mean"] <= df["bwd_pkt_len_max"] + 1e-6,
        "fwd_bytes_le_max_x_pkts": df["fwd_bytes"] <= df["fwd_pkt_len_max"] * df["fwd_pkts"] + 1e-6,
        "bwd_bytes_le_max_x_pkts": df["bwd_bytes"] <= df["bwd_pkt_len_max"] * df["bwd_pkts"] + 1e-6,
        "iat_max_le_duration": df["flow_iat_max"] <= df["flow_duration"] + 1e-6,
        "no_bwd_bytes_without_bwd_pkts": ~((df["bwd_pkts"] == 0) & (df["bwd_bytes"] > 0)),
    }
    res = {k: float(v.mean()) for k, v in rules.items()}
    res["all_rules"] = float(np.logical_and.reduce([v.values for v in rules.values()]).mean())
    return res


def fidelity(real: pd.DataFrame, synth: pd.DataFrame, fs: FeatureSpace, n_c2st: int = 20000, seed: int = 0) -> dict:
    rz = (slog(real[CONTINUOUS].astype(float).values) - fs.mu) / fs.sd
    sz = (slog(synth[CONTINUOUS].astype(float).values) - fs.mu) / fs.sd
    w1 = {c: float(wasserstein_distance(rz[:, i], sz[:, i])) for i, c in enumerate(CONTINUOUS)}
    cr, cs = np.corrcoef(rz.T), np.corrcoef(sz.T)
    corr_diff = float(np.nanmean(np.abs(cr - cs)[np.triu_indices(len(CONTINUOUS), 1)]))
    tvd = {}
    for c in DISCRETE + ["label"]:
        p = real[c].astype(str).value_counts(normalize=True)
        q = synth[c].astype(str).value_counts(normalize=True)
        tvd[c] = float(0.5 * p.subtract(q, fill_value=0).abs().sum())
    rng = np.random.default_rng(seed)
    n = min(n_c2st, len(real), len(synth))
    a = fs(real.iloc[rng.choice(len(real), n, replace=False)])
    b = fs(synth.iloc[rng.choice(len(synth), n, replace=False)])
    X, y = np.vstack([a, b]), np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=seed), X, y, cv=5, method="predict_proba")[:, 1]
    return {"w1_mean": float(np.mean(list(w1.values()))), "w1": w1, "corr_diff": corr_diff, "tvd": tvd,
            "c2st_auc": float(roc_auc_score(y, p)), "validity": validity(synth)}


# ------------------------------------------------------------------ privacy
def _tpr_at(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def _attack_summary(y, s):
    return {"auc": float(roc_auc_score(y, s)),
            "tpr_at_fpr_1pct": _tpr_at(y, s, 0.01),
            "tpr_at_fpr_0.1pct": _tpr_at(y, s, 0.001),
            "advantage": float(max(np.abs(roc_curve(y, s)[1] - roc_curve(y, s)[0])))}


def record_mia(members: pd.DataFrame, nonmembers: pd.DataFrame, synth: pd.DataFrame, fs: FeatureSpace,
               n: int = 5000, seed: int = 0) -> dict:
    """Distance-to-closest-synthetic-record attack: closer => member."""
    rng = np.random.default_rng(seed)
    n = min(n, len(members), len(nonmembers))
    m = fs(members.iloc[rng.choice(len(members), n, replace=False)])
    o = fs(nonmembers.iloc[rng.choice(len(nonmembers), n, replace=False)])
    nn_ = NearestNeighbors(n_neighbors=1).fit(fs(synth))
    dm, do = nn_.kneighbors(m)[0][:, 0], nn_.kneighbors(o)[0][:, 0]
    y, s = np.r_[np.ones(n), np.zeros(n)], -np.r_[dm, do]
    out = _attack_summary(y, s)
    out["dcr_ratio_median"] = float(np.median(dm) / (np.median(do) + 1e-12))
    return out


def host_mia(member_hosts: list, nonmember_hosts: list, reference: pd.DataFrame, synth: pd.DataFrame,
             fs: FeatureSpace, max_flows_per_host: int = 200, seed: int = 0) -> dict:
    """Host-level membership inference. `reference` holds traffic of every
    candidate host from days NOT used for training (the attacker's own
    observation of the host). A host scores high if its reference flows sit
    unusually close to the synthetic data, relative to a population baseline."""
    ref = reference[reference["host"].isin(set(member_hosts) | set(nonmember_hosts))]
    ref = (ref.sample(frac=1.0, random_state=seed).groupby("host", group_keys=False)
              .head(max_flows_per_host).reset_index(drop=True))
    Xr = fs(ref)
    # (a) raw: distance of each reference flow to the closest synthetic flow
    d_syn = NearestNeighbors(n_neighbors=1).fit(fs(synth)).kneighbors(Xr)[0][:, 0]
    # (b) population baseline: distance to the closest reference flow of ANOTHER
    # host. A host whose traffic is simply typical is close to everything; the
    # log-ratio removes that, leaving "closer to the synthetic data than to the
    # population" (likelihood-ratio calibration, as in LiRA / TraceBleed).
    kk = min(30, len(ref) - 1)
    dist, idx = NearestNeighbors(n_neighbors=kk + 1).fit(Xr).kneighbors(Xr)
    hosts = ref["host"].values
    other = hosts[idx] != hosts[:, None]
    first = np.where(other.any(1), other.argmax(1), kk)
    d_pop = dist[np.arange(len(ref)), np.minimum(first, kk)]
    ref = ref.assign(_raw=-np.log(d_syn + 1e-9), _lr=np.log(d_pop + 1e-9) - np.log(d_syn + 1e-9))
    mset = set(member_hosts)
    agg = ref.groupby("host").agg(raw=("_raw", "median"), lr=("_lr", "mean"),
                                  lr_frac=("_lr", lambda v: float((v > 0).mean())))
    y = np.array([1 if h in mset else 0 for h in agg.index])
    if len(np.unique(y)) < 2:
        return {"auc": None, "note": "need member and non-member hosts in the reference set"}
    out = {name: _attack_summary(y, agg[col].values) for name, col in
           (("raw_distance", "raw"), ("likelihood_ratio", "lr"), ("lr_fraction", "lr_frac"))}
    # headline number = the pre-specified likelihood-ratio attack (taking the max
    # over attacks after seeing results would bias the AUC upwards)
    out.update({"auc": out["likelihood_ratio"]["auc"],
                "n_member_hosts": int(y.sum()), "n_nonmember_hosts": int((1 - y).sum())})
    return out


# ------------------------------------------------------------- canary audit
def make_canaries(template: pd.DataFrame, n_canaries: int, flows_per_canary: int, seed: int = 0,
                  benign_label: str = "BENIGN") -> pd.DataFrame:
    """Artificial hosts with a distinctive but protocol-valid fingerprint, for
    empirical privacy auditing (canary insertion; cf. Jagielski et al. 2020,
    Nasr et al. 2021). Each canary copies one real benign flow and repeats it with
    small jitter, with a unique initial TCP window and a fixed rare port bucket, so
    its flows sit in an otherwise empty region of feature space."""
    rng = np.random.default_rng(seed)
    base = template[template["label"] == benign_label]
    rows = []
    for i in range(n_canaries):
        t = base.iloc[rng.integers(len(base))].copy()
        win = 1000 + 97 * i                       # unique, rarely seen window value
        for _ in range(flows_per_canary):
            r = t.copy()
            for c in CONTINUOUS:
                if c not in ("init_fwd_win", "init_bwd_win"):
                    r[c] = float(r[c]) * float(np.exp(rng.normal(0, 0.05)))
            r["init_fwd_win"], r["init_bwd_win"] = float(win), float(win + 13)
            r["dst_port_bucket"], r["protocol"] = "3268", "6"
            r["host"] = f"canary-{i}"
            rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)


def canary_audit(canaries: pd.DataFrame, inserted: list, synth: pd.DataFrame, fs: FeatureSpace) -> dict:
    """Score each canary by how close the synthetic data comes to its centroid,
    relative to the typical synthetic nearest-neighbour distance. AUC over
    inserted vs held-out canaries; ~0.5 means the release does not reveal them."""
    Xs = fs(synth)
    nn_ = NearestNeighbors(n_neighbors=5).fit(Xs)
    base = np.median(NearestNeighbors(n_neighbors=2).fit(Xs).kneighbors(Xs[:5000])[0][:, 1]) + 1e-9
    scores, y = [], []
    for h, g in canaries.groupby("host"):
        c = fs(g).mean(0, keepdims=True)
        d = nn_.kneighbors(c)[0][0]
        scores.append(-np.log(d.mean() / base))
        y.append(1 if h in set(inserted) else 0)
    y, s = np.array(y), np.array(scores)
    out = _attack_summary(y, s)
    out["n_inserted"], out["n_heldout"] = int(y.sum()), int((1 - y).sum())
    return out
