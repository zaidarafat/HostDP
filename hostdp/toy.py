"""Toy flow data with the structure that matters for this paper: hosts with
heavy-tailed flow counts and host-specific signatures, several days, and
imbalanced attack classes. Used only to test the pipeline end to end."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CONTINUOUS, port_bucket

CLASSES = {"Benign": 0.90, "DDoS attacks-LOIC-HTTP": 0.05, "DoS attacks-Hulk": 0.03,
           "FTP-BruteForce": 0.015, "Infilteration": 0.004, "SQL Injection": 0.001}


def make_toy(n_hosts=120, days=("2018-02-14", "2018-02-15", "2018-02-16", "2018-02-21"), mean_flows=300,
             seed=0, net="172.31.64.", public=False) -> pd.DataFrame:
    rng = np.random.default_rng(seed + (1000 if public else 0))
    rows = []
    labels, probs = list(CLASSES), np.array(list(CLASSES.values()))
    for h in range(n_hosts):
        ip = f"{net}{h + 2}"
        sig = rng.normal(0, 0.6, size=len(CONTINUOUS))          # host fingerprint
        fav_port = rng.choice([80, 443, 53, 22, 445, 3389, 8080])
        for day in days:
            n = int(rng.pareto(1.5) * mean_flows / 3) + 5
            lab = rng.choice(labels, size=n, p=probs)
            for l in lab:
                ci = labels.index(l)
                base = np.exp(rng.normal(3 + ci * 0.7 + sig, 1.0))
                r = dict(zip(CONTINUOUS, base))
                r["init_fwd_win"] = float(rng.choice([-1, 8192, 26883, 65535]))
                r["init_bwd_win"] = float(rng.choice([-1, 211, 32738]))
                for f in ("syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt"):
                    r[f] = float(rng.integers(0, 2))
                r["protocol"] = "17" if (fav_port == 53 and l == "Benign") else "6"
                port = 21 if "FTP" in l else (fav_port if l == "Benign" else 80)
                r["dst_port_bucket"] = port_bucket(port)
                outside = f"18.219.{rng.integers(0, 255)}.{rng.integers(1, 255)}"
                r["src_ip"], r["dst_ip"] = (ip, outside) if l == "Benign" else (outside, ip)
                r["timestamp"] = pd.Timestamp(day) + pd.Timedelta(seconds=int(rng.integers(0, 86400)))
                r["day"], r["label"], r["host"], r["both_internal"] = day, l, ip, False
                rows.append(r)
    return pd.DataFrame(rows)
