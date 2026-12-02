"""Loading CICFlowMeter flow tables (CIC-IDS2017, CSE-CIC-IDS2018, corrected
versions by Engelen et al. / Liu et al.) into one canonical schema, and
attributing each flow to the internal host that owns it.

The privacy unit of HostDP-CTGAN is an *internal host*: two datasets are
neighbours if they differ in all flows owned by one internal host.
"""
from __future__ import annotations

import glob
import ipaddress
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Canonical schema
# --------------------------------------------------------------------------
CONTINUOUS = [
    "flow_duration", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes",
    "fwd_pkt_len_max", "fwd_pkt_len_mean", "bwd_pkt_len_max", "bwd_pkt_len_mean",
    "flow_iat_mean", "flow_iat_std", "flow_iat_max",
    "syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt",
    "init_fwd_win", "init_bwd_win",
]
DISCRETE = ["protocol", "dst_port_bucket"]
META = ["src_ip", "dst_ip", "timestamp", "day", "label", "host"]

# synonyms -> canonical (keys are normalised: lowercase, alnum only)
_SYN = {
    "srcip": "src_ip", "sourceip": "src_ip",
    "dstip": "dst_ip", "destinationip": "dst_ip",
    "dstport": "dst_port", "destinationport": "dst_port",
    "protocol": "protocol",
    "timestamp": "timestamp",
    "flowduration": "flow_duration",
    "totfwdpkts": "fwd_pkts", "totalfwdpackets": "fwd_pkts", "totalfwdpacket": "fwd_pkts",
    "totbwdpkts": "bwd_pkts", "totalbackwardpackets": "bwd_pkts", "totalbwdpackets": "bwd_pkts",
    "totalbwdpacket": "bwd_pkts",
    "totlenfwdpkts": "fwd_bytes", "totallengthoffwdpackets": "fwd_bytes",
    "totallengthoffwdpacket": "fwd_bytes", "fwdpacketslengthtotal": "fwd_bytes",
    "totlenbwdpkts": "bwd_bytes", "totallengthofbwdpackets": "bwd_bytes",
    "totallengthofbwdpacket": "bwd_bytes", "bwdpacketslengthtotal": "bwd_bytes",
    "fwdpktlenmax": "fwd_pkt_len_max", "fwdpacketlengthmax": "fwd_pkt_len_max",
    "fwdpktlenmean": "fwd_pkt_len_mean", "fwdpacketlengthmean": "fwd_pkt_len_mean",
    "bwdpktlenmax": "bwd_pkt_len_max", "bwdpacketlengthmax": "bwd_pkt_len_max",
    "bwdpktlenmean": "bwd_pkt_len_mean", "bwdpacketlengthmean": "bwd_pkt_len_mean",
    "flowiatmean": "flow_iat_mean", "flowiatstd": "flow_iat_std", "flowiatmax": "flow_iat_max",
    "synflagcnt": "syn_cnt", "synflagcount": "syn_cnt",
    "finflagcnt": "fin_cnt", "finflagcount": "fin_cnt",
    "rstflagcnt": "rst_cnt", "rstflagcount": "rst_cnt",
    "pshflagcnt": "psh_cnt", "pshflagcount": "psh_cnt",
    "ackflagcnt": "ack_cnt", "ackflagcount": "ack_cnt",
    "initfwdwinbyts": "init_fwd_win", "initwinbytesforward": "init_fwd_win",
    "fwdinitwinbytes": "init_fwd_win",
    "initbwdwinbyts": "init_bwd_win", "initwinbytesbackward": "init_bwd_win",
    "bwdinitwinbytes": "init_bwd_win",
    "label": "label",
    "attemptedcategory": "attempted_category",
}

# Ports kept as their own category; everything else -> "other"/"ephemeral".
WELL_KNOWN_PORTS = [20, 21, 22, 23, 25, 53, 80, 110, 123, 135, 137, 138, 139, 143,
                    389, 443, 445, 993, 995, 1433, 3268, 3306, 3389, 5353, 8080, 8443]


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", c.lower())


def canonicalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        k = _norm(c)
        if k in _SYN and _SYN[k] not in ren.values():
            ren[c] = _SYN[k]
    return df.rename(columns=ren)


def port_bucket(p) -> str:
    try:
        p = int(p)
    except (TypeError, ValueError):
        return "other"
    if p in WELL_KNOWN_PORTS:
        return str(p)
    if p < 1024:
        return "other_wk"
    if p < 49152:
        return "registered"
    return "ephemeral"


# --------------------------------------------------------------------------
# Label harmonisation (fine labels kept; coarse family used to map public
# CIC-IDS2017 labels onto the private label space for pretraining)
# --------------------------------------------------------------------------
def label_family(label: str) -> str:
    l = _norm(str(label))
    if l in ("benign", "normal"):
        return "Benign"
    if "ddos" in l or "loic" in l or "hoic" in l:
        return "DDoS"
    if "dos" in l or "hulk" in l or "slowloris" in l or "slowhttp" in l or "goldeneye" in l:
        return "DoS"
    if "sql" in l:
        return "SQL-Injection"
    if "xss" in l:
        return "XSS"
    if "web" in l or ("brute" in l and "web" in l):
        return "Web-BruteForce"
    if "ftp" in l or "ssh" in l or "patator" in l or "brute" in l:
        return "BruteForce"
    if "bot" in l:
        return "Bot"
    if "infil" in l:
        return "Infiltration"
    if "portscan" in l or "scan" in l:
        return "PortScan"
    if "heartbleed" in l:
        return "Heartbleed"
    return "Other"


# --------------------------------------------------------------------------
# Host attribution
# --------------------------------------------------------------------------
@dataclass
class HostPolicy:
    """How flows are attributed to internal hosts.

    internal_nets: CIDRs of the protected (victim) network. CSE-CIC-IDS2018's
    victim network is inside 172.31.0.0/16; CIC-IDS2017's is 192.168.10.0/24.
    internal_internal: what to do with flows whose both endpoints are internal.
      "initiator" -> owned by the source host (the responder is then NOT
                     protected for that flow; reported as a limitation);
      "drop"      -> removed, which makes the host-level guarantee exact.
    """
    internal_nets: list = field(default_factory=lambda: ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"])
    internal_internal: str = "initiator"
    exclude_hosts: list = field(default_factory=list)  # e.g. DNS/DC servers treated as public infrastructure

    def __post_init__(self):
        self._nets = [ipaddress.ip_network(n) for n in self.internal_nets]

    def is_internal(self, ip) -> bool:
        try:
            a = ipaddress.ip_address(str(ip).strip())
        except ValueError:
            return False
        return any(a in n for n in self._nets)


def attribute_hosts(df: pd.DataFrame, policy: HostPolicy) -> pd.DataFrame:
    """Adds column `host` (owner). Drops flows with no internal endpoint."""
    if "src_ip" not in df or "dst_ip" not in df:
        raise ValueError("Host-level privacy needs src_ip/dst_ip. Most processed CSE-CIC-IDS2018 CSVs drop "
                         "the IP columns; use the corrected re-extraction (Liu et al., CNS 2022) or the "
                         "TrafficLabelling CSVs.")
    uniq = pd.unique(pd.concat([df["src_ip"], df["dst_ip"]]).astype(str))
    internal = {ip: policy.is_internal(ip) for ip in uniq}
    s_in = df["src_ip"].astype(str).map(internal)
    d_in = df["dst_ip"].astype(str).map(internal)
    both = s_in & d_in
    out = df.copy()
    out["both_internal"] = both
    out["host"] = np.where(s_in, out["src_ip"].astype(str),
                           np.where(d_in, out["dst_ip"].astype(str), None))
    out = out[out["host"].notna()]
    if policy.internal_internal == "drop":
        out = out[~out["both_internal"]]
    if policy.exclude_hosts:
        out = out[~out["host"].isin(policy.exclude_hosts)]
    return out


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _parse_ts(s: pd.Series) -> pd.Series:
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S"):
        t = pd.to_datetime(s, format=fmt, errors="coerce")
        if t.notna().mean() > 0.9:
            return t
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def load_flows(path_or_glob: str, policy: HostPolicy | None = None, max_rows_per_file: int | None = None,
               usecols_only: bool = True) -> pd.DataFrame:
    files = sorted(glob.glob(path_or_glob)) if any(ch in path_or_glob for ch in "*?") else (
        sorted(glob.glob(os.path.join(path_or_glob, "*.csv"))) + sorted(glob.glob(os.path.join(path_or_glob, "*.parquet")))
        if os.path.isdir(path_or_glob) else [path_or_glob])
    if not files:
        raise FileNotFoundError(path_or_glob)
    parts = []
    for f in files:
        if f.endswith(".parquet"):
            d = pd.read_parquet(f)
        else:
            d = pd.read_csv(f, nrows=max_rows_per_file, low_memory=False, encoding="latin-1")
        d = canonicalise_columns(d)
        # repeated header lines inside some CIC CSVs
        if "label" in d:
            d = d[d["label"].astype(str).str.lower() != "label"]
        d["source_file"] = os.path.basename(f)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    need = set(CONTINUOUS) | {"protocol", "dst_port", "label"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing canonical columns: {sorted(missing)}")
    for c in CONTINUOUS + ["protocol", "dst_port"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[CONTINUOUS] = df[CONTINUOUS].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=CONTINUOUS + ["protocol", "dst_port"])
    df["protocol"] = df["protocol"].astype(int).astype(str)
    df["dst_port_bucket"] = df["dst_port"].map(port_bucket)
    df["label"] = df["label"].astype(str).str.strip()
    if "timestamp" in df:
        df["timestamp"] = _parse_ts(df["timestamp"].astype(str))
        df["day"] = df["timestamp"].dt.date.astype(str)
    else:
        df["day"] = df["source_file"]
    if policy is not None:
        df = attribute_hosts(df, policy)
    keep = [c for c in CONTINUOUS + DISCRETE + META + ["both_internal", "source_file"] if c in df.columns]
    return df[keep].reset_index(drop=True) if usecols_only else df


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def time_split(df: pd.DataFrame, test_days: list[str] | None = None, test_frac: float = 0.3):
    """Temporal hold-out.

    test_days given -> whole days held out (only valid when every class occurs
    on several days, e.g. TON_IoT).
    test_days None  -> within-day split: in each day the last `test_frac` of
    the time span is held out. Needed for CSE-CIC-IDS2018, where each attack
    family runs on its own day(s), so a day-disjoint split would leave classes
    unseen in training."""
    if test_days:
        te = df["day"].isin(test_days)
        return df[~te].reset_index(drop=True), df[te].reset_index(drop=True)
    if "timestamp" not in df or df["timestamp"].isna().all():
        raise ValueError("temporal split needs timestamps")
    # Stratified temporal split: within every (day, label) group the latest
    # `test_frac` of flows (by time) are held out. Attacks in CSE-CIC-IDS2018
    # run in 1-2 hour windows, so a single time cut per day would leave whole
    # classes on one side; this keeps "test after train" inside every class.
    r = df.groupby(["day", "label"])["timestamp"].rank(method="first", pct=True)
    te = r > (1 - test_frac)
    return df[~te].reset_index(drop=True), df[te].reset_index(drop=True)


def host_split(df: pd.DataFrame, frac_nonmember: float = 0.3, seed: int = 0):
    """Splits hosts into members (training) and non-members (held out). Used
    by the host-level membership-inference audit."""
    rng = np.random.default_rng(seed)
    hosts = np.array(sorted(df["host"].unique()))
    rng.shuffle(hosts)
    n_out = int(round(len(hosts) * frac_nonmember))
    out = set(hosts[:n_out])
    m = df["host"].isin(out)
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)


def bound_contributions(df: pd.DataFrame, k: int | None, per: str = "host_day", seed: int = 0) -> pd.DataFrame:
    """Contribution bounding: keep at most k flows per host (per day if
    per == "host_day", total if per == "host"). The guarantee is then stated
    with the total cap K = k * n_days (host_day) or K = k (host)."""
    if k is None:
        return df.copy()
    keys = ["host", "day"] if per == "host_day" else ["host"]
    return (df.sample(frac=1.0, random_state=seed)
              .groupby(keys, group_keys=False).head(k)
              .reset_index(drop=True))


def max_flows_per_host(df: pd.DataFrame) -> int:
    return int(df.groupby("host").size().max())
