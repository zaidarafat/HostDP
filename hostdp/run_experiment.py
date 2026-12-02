"""Main experiment runner (methods x epsilons x seeds) -> results/*.jsonl

  python -m hostdp.run_experiment --config configs/cicids2018.json
  python -m hostdp.run_experiment --toy            # end-to-end test on toy data
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

from .data import HostPolicy, host_split, load_flows, time_split
from .evaluate import FeatureSpace, canary_audit, fidelity, host_mia, make_canaries, record_mia, utility
from .synthesizer import Config, HostDPCTGAN, HybridDP
from .repair import repair
from .evaluate import validity

METHODS = {
    # name: (privacy unit, extra Config fields)
    "ctgan":           ("none",   {}),
    "dpctgan_record":  ("record", {"groups_per_batch": 512}),
    "hostdp":          ("host",   {}),
    "hostdp_nopre":    ("host",   {"pretrain_epochs": 0}),      # ablation: no public pretraining
    "hostdp_nobal":    ("host",   {"balance_beta": 0.0}),       # ablation: no balanced sampling
    "hybrid":          ("hybrid", {}),                          # host-level DP for benign, record-level for attacks
    "hybrid_nopre":    ("hybrid", {"pretrain_epochs": 0}),
    "hybrid_tree":     ("hybrid", {"_benign": "tree"}),         # main method: HostDP-Tree benign + record-DP attacks
    "hybrid_public":   ("hybrid", {"_benign": "public"}),       # proxy baseline: public benign, no private benign data
}
EXTERNAL = {"aim", "netdpsyn", "pategan"}  # run with their own code, see README


def cap_attacks(df, cfg, seed):
    """Training-set cap on flows per attack class (compute budget). Data-independent
    choice of which flows to keep is a uniform sample, applied before DP."""
    bl, k = cfg.get("benign_label", "BENIGN"), cfg["max_train_attack_per_class"]
    a = df[df["label"] != bl].sample(frac=1.0, random_state=seed).groupby("label", group_keys=False).head(k)
    return pd.concat([df[df["label"] == bl], a], ignore_index=True)


def smote_baseline(train, seed):
    from imblearn.over_sampling import SMOTENC
    from .data import CONTINUOUS, DISCRETE
    X, y = train[CONTINUOUS + DISCRETE].reset_index(drop=True), train["label"].values
    vc = pd.Series(y).value_counts()
    k = int(max(1, min(5, vc.min() - 1)))
    sm = SMOTENC(categorical_features=[len(CONTINUOUS) + i for i in range(len(DISCRETE))],
                 k_neighbors=k, random_state=seed)
    Xr, yr = sm.fit_resample(X, y)
    out = Xr.copy()
    out["label"] = yr
    return out


def run(cfg: dict, private: pd.DataFrame, public: pd.DataFrame | None, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tr_days, te_days = time_split(private, cfg.get("test_days"), cfg.get("test_frac", 0.3))
    for seed in cfg["seeds"]:
        if cfg.get("host_split_benign_only"):
            b = tr_days[tr_days["label"] == cfg.get("benign_label", "BENIGN")]
            mb, nonmembers = host_split(b, cfg.get("nonmember_frac", 0.3), seed)
            members = pd.concat([mb, tr_days[tr_days["label"] != cfg.get("benign_label", "BENIGN")]], ignore_index=True)
        else:
            members, nonmembers = host_split(tr_days, cfg.get("nonmember_frac", 0.3), seed)
        bl = cfg.get("benign_label", "BENIGN")
        member_hosts = sorted(members.loc[members["label"] == bl, "host"].unique()) if cfg.get("host_split_benign_only") \
            else sorted(members["host"].unique())
        nonmember_hosts = sorted(nonmembers["host"].unique())
        test = te_days[~te_days["host"].isin(nonmember_hosts)] if cfg.get("test_exclude_nonmembers") else te_days
        classes = sorted(members["label"].unique())
        share = members["label"].value_counts(normalize=True)
        minority = cfg.get("minority") or [c for c in classes if share.get(c, 0) < cfg.get("minority_share", 0.01)]
        fs = FeatureSpace(members)
        canary_in = []
        if cfg.get("canaries"):
            cn = cfg["canaries"]
            # Canaries must not be derived from member data: a canary copied from a member flow is
            # scored higher by any generator that fits the members, whether or not it was inserted.
            # Default template: public benign flows (independent of the private training data).
            if cn.get("template", "public") == "public" and public is not None:
                from .data import label_family
                tmpl = public[public["label"].map(label_family) == "Benign"].assign(label=bl)
            elif cn.get("template") == "nonmembers":
                tmpl = nonmembers
            else:
                tmpl = members
            canaries = make_canaries(tmpl, 2 * cn["n"], cn["flows"], seed, bl)
            canary_in = [f"canary-{i}" for i in range(0, 2 * cn["n"], 2)]
            members = pd.concat([members, canaries[canaries["host"].isin(canary_in)]], ignore_index=True)
        # record-level MIA must compare like with like: when only benign hosts are split,
        # members for the attack are the benign member flows (non-members are benign too)
        mia_members = members[(members["label"] == bl) & ~members["host"].astype(str).str.startswith("canary-")] if cfg.get("host_split_benign_only") else members
        n_synth = cfg.get("n_synth", len(members))

        def log(rec):
            rec.update({"seed": seed, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            with open(out_path, "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            print(json.dumps({k: rec[k] for k in ("method", "epsilon", "seed") if k in rec}),
                  "macroF1(rf)=", rec.get("utility", {}).get("rf", {}).get("macro_f1"),
                  "minority(rf)=", rec.get("utility", {}).get("rf", {}).get("minority_recall"),
                  "hostMIA=", rec.get("host_mia", {}).get("auc"),
                  "canary=", rec.get("canary_audit", {}).get("auc"))

        clfs = tuple(cfg.get("classifiers", ["rf", "xgb", "mlp"]))
        test_benign = test[test["label"] == bl]
        mb_real = members[(members["label"] == bl) & ~members["host"].astype(str).str.startswith("canary-")]
        if public is not None:
            from .data import label_family
            pubb = public[public["label"].map(label_family) == "Benign"]
            log({"method": "ref_public_benign", "epsilon": None,
                 "fidelity_benign": fidelity(test_benign, pubb.sample(min(len(pubb), n_synth), random_state=seed), fs, n_c2st=10000, seed=seed)})
        log({"method": "ref_real_benign", "epsilon": None,
             "fidelity_benign": fidelity(test_benign, mb_real.sample(min(len(mb_real), n_synth), random_state=seed), fs, n_c2st=10000, seed=seed)})
        # real-data reference (TRTR)
        log({"method": "real", "epsilon": None,
             "utility": utility(members, test, fs, classes, minority, clfs, seed),
             "record_mia": record_mia(mia_members, nonmembers, members.sample(min(len(members), n_synth), random_state=seed), fs, seed=seed),
             "host_mia": host_mia(member_hosts, nonmember_hosts, te_days, members, fs, seed=seed),
             **({"canary_audit": canary_audit(canaries, canary_in, members, fs)} if canary_in else {})})
        if "smote" in cfg["methods"]:
            syn = smote_baseline(members if cfg.get("max_train_attack_per_class") is None
                                 else cap_attacks(members, cfg, seed).groupby("label", group_keys=False)
                                 .head(cfg.get("smote_max_per_class", 20000)), seed)
            log({"method": "smote", "epsilon": None, "utility": utility(syn, test, fs, classes, minority, clfs, seed),
                 "fidelity": fidelity(members, syn, fs, seed=seed),
                 "host_mia": host_mia(member_hosts, nonmember_hosts, te_days, syn, fs, seed=seed),
                 "record_mia": record_mia(mia_members, nonmembers, syn, fs, seed=seed),
                 **({"canary_audit": canary_audit(canaries, canary_in, syn, fs)} if canary_in else {})})
        attack_cache = {}  # eps -> trained record-DP attack model, shared by all hybrid variants of this seed
        for m in cfg["methods"]:
            if m in ("smote", "real") or m in EXTERNAL:
                continue
            unit, extra = METHODS[m]
            eps_list = [float("inf")] if unit == "none" else cfg.get("method_epsilons", {}).get(m, cfg["epsilons"])
            for eps in eps_list:
                kw = {**cfg.get("model", {}), **extra, **cfg.get("method_overrides", {}).get(m, {})}
                bm = kw.pop("_benign", "ctgan")
                c = Config(privacy=unit, epsilon=eps, seed=seed, **kw)
                t = time.time()
                share_attack = unit == "hybrid" and c.pretrain_epochs == cfg.get("model", {}).get("pretrain_epochs", c.pretrain_epochs)
                model = (HybridDP(c, benign_label=bl, attack_cfg=cfg.get("attack_model"), benign_model=bm, tree_cfg=cfg.get("tree_model"),
                                  attack_prefit=attack_cache.get(eps) if share_attack else None)
                         if unit == "hybrid" else HostDPCTGAN(c)).fit(
                    members if cfg.get("max_train_attack_per_class") is None else cap_attacks(members, cfg, seed),
                    public, classes=classes)
                if unit == "hybrid" and share_attack:
                    attack_cache[eps] = model.ma
                syn = model.sample(n_synth)
                valid_raw = validity(syn)["all_rules"]
                if cfg.get("repair", True):
                    syn = repair(syn)
                rec = {"method": m, "epsilon": eps, "privacy": model.privacy_report, "validity_raw": valid_raw,
                       "fidelity_benign": fidelity(test_benign, syn[syn["label"] == bl], fs, n_c2st=10000, seed=seed),
                       "noisy_counts": dict(zip(classes, model.noisy_counts.round(1).tolist())),
                       "utility": utility(syn, test, fs, classes, minority, clfs, seed),
                       "augment": utility(pd.concat([members, syn[syn["label"].isin(minority)]]), test, fs,
                                          classes, minority, ("rf",), seed),
                       "fidelity": fidelity(members, syn, fs, seed=seed),
                       "record_mia": record_mia(mia_members, nonmembers, syn, fs, seed=seed),
                       "host_mia": host_mia(member_hosts, nonmember_hosts, te_days, syn, fs, seed=seed),
                       "seconds": round(time.time() - t, 1)}
                if canary_in:
                    rec["canary_audit"] = canary_audit(canaries, canary_in, syn, fs)
                log(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--toy", action="store_true")
    a = ap.parse_args()
    if a.toy:
        from .toy import make_toy
        private = make_toy(n_hosts=80, mean_flows=60)
        public = make_toy(n_hosts=60, mean_flows=60, public=True, net="192.168.10.")
        cfg = {"test_days": None, "seeds": [0], "epsilons": [1.0], "n_synth": 6000,
               "methods": ["hybrid_tree", "hybrid_public", "hybrid"], "classifiers": ["rf"],
               "minority_share": 0.02, "canaries": {"n": 10, "flows": 100, "template": "public"}, "benign_label": "Benign",
               "model": {"epochs": 3, "pretrain_epochs": 1, "verbose": False}}
        run(cfg, private, public, "results/toy.jsonl")
        return
    cfg = json.load(open(a.config))
    pol = HostPolicy(internal_nets=cfg["private"]["nets"], internal_internal=cfg["private"].get("internal_internal", "initiator"),
                     exclude_hosts=cfg["private"].get("exclude_hosts", []))
    private = load_flows(cfg["private"]["path"], pol, cfg["private"].get("max_rows_per_file"))
    public = None
    if cfg.get("public"):
        public = load_flows(cfg["public"]["path"], None, cfg["public"].get("max_rows_per_file"))
    run(cfg, private, public, cfg.get("out", "results/run.jsonl"))


if __name__ == "__main__":
    main()
