# HostDP: host-level differentially private synthetic flows for intrusion detection

Code and results for the paper

> Z. Arafat, M. Ronkin. *Protecting Bystander Hosts in Shared Intrusion-Detection Data: Host-Level Differentially Private Synthetic Flows and the Price of Host-Level Privacy.*

The release protects **benign** traffic at the level of the internal **host** (HostDP-Tree) and **attack** traffic at the level of the **flow** (DP-CTGAN), with a parallel-composition guarantee. The repository also contains the baselines, the evaluation (utility, fidelity, membership inference, canary audit) and the raw per-run results behind every table and figure.

## Layout

| Path | Contents |
|---|---|
| `hostdp/marginal.py` | **HostDP-Tree**: public bins + public Chow–Liu tree, 20 noisy two-way tables, Gaussian noise σ·K (host-level DP) |
| `hostdp/synthesizer.py` | DP-CTGAN (record-level), HostDP-CTGAN (host-level DP-SGD, ablation), `HybridDP` (benign model: `tree`, `ctgan` or `public` proxy) |
| `hostdp/accountant.py` | RDP accounting and noise calibration |
| `hostdp/repair.py` | protocol-constraint repair (post-processing) |
| `hostdp/data.py` | flow loading, host attribution, contribution bounding, temporal and host splits |
| `hostdp/evaluate.py` | TSTR utility, fidelity, record/host membership inference, canary construction and audit |
| `hostdp/run_experiment.py` | experiment runner (methods × ε × seeds → JSON lines) |
| `configs/main_run.json`, `configs/replication_run.json` | configurations of the two runs reported in the paper |
| `scripts/sample_flows.py` | builds the data sample from the corrected CIC datasets |
| `scripts/kaggle/` | the notebook cells used to run both experiments on Kaggle (2 × T4 GPUs) |
| `scripts/timing.py` | wall-clock measurements (Table 7) |
| `scripts/canary_control.py` | no-insertion control of the canary audit (Section 6.4) |
| `results/main_run/`, `results/replication_run/` | raw per-run metrics, summary statistics and notes |
| `analysis/` | paired Wilcoxon tests and figure scripts |

## Data

The data are **not** redistributed. Download the corrected flow datasets of Liu et al. (CNS 2022), which keep source and destination IP addresses:
CSE-CIC-IDS2018 (private data) and CIC-IDS2017 (public data). Then build the samples used in the paper:

```bash
# CSE-CIC-IDS2018: one call per day file inside the zip (use the file names as they appear in the zip)
python scripts/sample_flows.py CSECICIDS2018_improved.zip Wednesday-14-02-2018.csv data/cicids2018/s_Wednesday-14-02-2018.csv 60 15000 172.31.0.0/16
# CIC-IDS2017: one call per day file (e.g.)
python scripts/sample_flows.py CICIDS2017_improved.zip monday.csv data/cicids2017/p17_monday.csv 400 5000 192.168.10.0/24
```

The sampler keeps up to B benign flows per internal host and day and up to A flows per attack class and day, and drops flows marked as attempted attacks. Its reservoir seed is now fixed per file (CRC32 of the file name); the sample used in the paper was drawn with an unfixed seed, so a regenerated sample will differ in individual flows but not in its composition (398,656 private flows, 454 internal hosts).

## Running

```bash
pip install -r requirements.txt
python -m hostdp.run_experiment --toy                              # end-to-end check on toy data (minutes, CPU)
python -m hostdp.run_experiment --config configs/main_run.json      # main run: ε ∈ {0.5,1,2,4,8}
python -m hostdp.run_experiment --config configs/replication_run.json  # replication run with the corrected canary audit
python analysis/paired_tests.py                                    # paired tests reported in the paper
python analysis/make_figures.py                                    # Figs. 2–4
```

The full runs need a GPU (`"device": "cuda"` in the configs). On Kaggle we split the five seeds over three processes on two T4 GPUs (`scripts/kaggle/`); within the 12-hour limit the main run completed all seeds for HostDP-Tree and the public proxy and seeds 0, 2, 4 for the DP-SGD methods (see Table 3 of the paper).

## Canary audit: a note

`configs/main_run.json` sets `"template": "members"`, which reproduces the canary construction of the main run: canaries copied from member flows. Section 6.4 of the paper shows that this construction is **biased** (a generator trained with no canary inserted already scores 0.47–0.60). Use `"template": "public"` (the default, as in `configs/replication_run.json`) for a valid audit.

## License

MIT (see `LICENSE`).
