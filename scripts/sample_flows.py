"""Stream one day of a corrected CIC flow dataset (Liu et al., CNS 2022) from its zip and keep a compact sample.
BENIGN: reservoir of B flows per (internal host, day); attacks: reservoir of A flows per (class, day).
Flows marked as attempted attacks (Attempted Category != -1) are dropped.

Usage: python scripts/sample_flows.py <zip> <member.csv> <out.csv> <B> <A> [internal_net]
  CSE-CIC-IDS2018 (private): B=60,  A=15000, internal_net=172.31.0.0/16  -> s_<day>.csv
  CIC-IDS2017     (public):  B=400, A=5000,  internal_net=192.168.10.0/24 -> p17_<day>.csv
"""
import zlib, sys, zipfile, io, random, ipaddress, csv
zpath, member, out, B, A = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
KEEP = ['Src IP','Dst IP','Dst Port','Protocol','Timestamp','Flow Duration','Total Fwd Packet','Total Bwd packets',
 'Total Length of Fwd Packet','Total Length of Bwd Packet','Fwd Packet Length Max','Fwd Packet Length Mean',
 'Bwd Packet Length Max','Bwd Packet Length Mean','Flow IAT Mean','Flow IAT Std','Flow IAT Max','SYN Flag Count',
 'FIN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','FWD Init Win Bytes','Bwd Init Win Bytes',
 'Label','Attempted Category']
net = ipaddress.ip_network(sys.argv[6] if len(sys.argv) > 6 else "172.31.0.0/16"); cache = {}
def internal(ip):
    r = cache.get(ip)
    if r is None:
        try: r = ipaddress.ip_address(ip) in net
        except ValueError: r = False
        cache[ip] = r
    return r
rnd = random.Random(zlib.crc32(member.encode()))  # fixed, process-independent seed
res, seen = {}, {}
with zipfile.ZipFile(zpath) as z, io.TextIOWrapper(z.open(member), encoding='latin-1') as f:
    hdr = f.readline().strip().split(','); idx = [hdr.index(c) for c in KEEP]
    i_s, i_d, i_l, i_a = hdr.index('Src IP'), hdr.index('Dst IP'), hdr.index('Label'), hdr.index('Attempted Category')
    for line in f:
        p = line.rstrip('\n').split(',')
        if len(p) != len(hdr) or p[i_a].strip() != '-1': continue
        lab = p[i_l]
        if lab == 'BENIGN':
            s, d = p[i_s], p[i_d]
            h = s if internal(s) else (d if internal(d) else None)
            if h is None: continue
            key, cap = ('B', h), B
        else:
            key, cap = ('A', lab), A
        n = seen.get(key, 0) + 1; seen[key] = n
        r = res.setdefault(key, [])
        if n <= cap: r.append([p[i] for i in idx])
        else:
            j = rnd.randrange(n)
            if j < cap: r[j] = [p[i] for i in idx]
with open(out, 'w', newline='') as g:
    w = csv.writer(g); w.writerow(KEEP)
    for r in res.values(): w.writerows(r)
print(member, sum(len(r) for r in res.values()), {k[1]: len(v) for k, v in res.items() if k[0] == 'A'})
