"""Gate 1: are there enough internal hosts for host-level DP to be usable?

Usage:
  python -m hostdp.host_stats --data "D:/data/CSE-CIC-IDS2018/*.csv" \
      --nets 172.31.0.0/16 --out gate1.json

Reports host counts, flows per host, class coverage by hosts, the share of
internal-to-internal flows, and, for each target eps, the noise multiplier
host-level DP-SGD needs and the resulting noise-to-signal ratio
sigma / (q * N_hosts) of the averaged gradient. Rough guide from the DP-SGD
literature: below ~0.05 training works well, 0.05-0.2 works with public
pretraining, above ~0.5 it rarely learns anything useful.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .accountant import calibrate
from .data import HostPolicy, bound_contributions, load_flows


def gate1_report(df, eps_list=(0.5, 1, 2, 4, 8), k_list=(8, 32, 128), hosts_per_batch=(8, 16, 32),
                 epochs=50, delta=None):
    n_hosts = df["host"].nunique()
    fph = df.groupby("host").size()
    delta = delta or 1.0 / (10 * n_hosts)
    cls = df.groupby("label").agg(flows=("host", "size"), hosts=("host", "nunique")).sort_values("flows")
    rep = {
        "n_flows": int(len(df)),
        "n_internal_hosts": int(n_hosts),
        "n_days": int(df["day"].nunique()),
        "flows_per_host": {p: float(np.percentile(fph, p)) for p in (50, 90, 99, 100)},
        "share_internal_to_internal": float(df["both_internal"].mean()) if "both_internal" in df else None,
        "classes": {str(k): {"flows": int(v.flows), "hosts": int(v.hosts)} for k, v in cls.iterrows()},
        "delta": delta,
        "noise_table": [],
    }
    for b in hosts_per_batch:
        q = min(1.0, b / n_hosts)
        steps = int(np.ceil(epochs / q))
        for eps in eps_list:
            try:
                c = calibrate(eps, delta, q, steps)
                nsr = c["sigma"] / (q * n_hosts)
            except ValueError:
                c, nsr = {"sigma": None}, None
            rep["noise_table"].append({"hosts_per_batch": b, "q": q, "steps": steps, "eps": eps,
                                       "sigma": c["sigma"], "noise_to_signal": nsr})
    rep["k_effect"] = {}
    for k in k_list:
        d = bound_contributions(df, k, per="host")
        rep["k_effect"][k] = {"flows_kept": int(len(d)),
                              "class_flows_kept": {str(a): int(b) for a, b in d["label"].value_counts().items()}}
    usable = [r for r in rep["noise_table"] if r["noise_to_signal"] is not None and r["noise_to_signal"] < 0.2]
    rep["verdict"] = ("PASS: some settings give noise-to-signal < 0.2" if usable else
                      "FAIL: noise dominates at every setting; use host-day units, more hosts, or stronger pretraining")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--nets", nargs="+", default=["172.31.0.0/16"])
    ap.add_argument("--internal-internal", default="initiator", choices=["initiator", "drop"])
    ap.add_argument("--max-rows-per-file", type=int, default=None)
    ap.add_argument("--out", default="gate1.json")
    a = ap.parse_args()
    pol = HostPolicy(internal_nets=a.nets, internal_internal=a.internal_internal)
    df = load_flows(a.data, pol, max_rows_per_file=a.max_rows_per_file)
    rep = gate1_report(df)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: rep[k] for k in ("n_flows", "n_internal_hosts", "n_days", "flows_per_host",
                                          "share_internal_to_internal", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
