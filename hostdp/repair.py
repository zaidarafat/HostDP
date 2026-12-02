"""Protocol-constraint repair. A fixed, data-independent map applied to synthetic
rows, so it is post-processing and leaves every DP guarantee unchanged."""
import numpy as np
import pandas as pd

COUNTS = ["fwd_pkts", "bwd_pkts", "syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt"]
NONNEG = ["flow_duration", "fwd_bytes", "bwd_bytes", "fwd_pkt_len_max", "fwd_pkt_len_mean",
          "bwd_pkt_len_max", "bwd_pkt_len_mean", "flow_iat_mean", "flow_iat_std", "flow_iat_max"]


def repair(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in COUNTS:
        d[c] = np.round(d[c].astype(float)).clip(lower=0)
    for c in NONNEG:
        d[c] = d[c].astype(float).clip(lower=0)
    d["fwd_pkts"] = d["fwd_pkts"].clip(lower=1)
    for s in ("fwd", "bwd"):
        mx, mn = f"{s}_pkt_len_max", f"{s}_pkt_len_mean"
        d[mx] = np.maximum(d[mx], d[mn])
        d[f"{s}_bytes"] = np.minimum(d[f"{s}_bytes"], d[mx] * d[f"{s}_pkts"])
    nob = d["bwd_pkts"] == 0
    d.loc[nob, ["bwd_bytes", "bwd_pkt_len_max", "bwd_pkt_len_mean"]] = 0.0
    d["flow_duration"] = np.maximum(d["flow_duration"], d["flow_iat_max"])
    d["flow_iat_mean"] = np.minimum(d["flow_iat_mean"], d["flow_iat_max"])
    udp = d["protocol"].astype(str) == "17"
    d.loc[udp, ["syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt"]] = 0.0
    return d
