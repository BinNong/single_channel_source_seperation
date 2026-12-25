# Paper 3 — Open-Set Single-Channel BSS for Communication Signals

> **Status (2026-12-25):** the current manuscript is
> `../paper3/electronics/main.tex`, *Label–Score Alignment Undermines
> SNR-Conditioned Out-of-Distribution Evaluation: A Controlled Study in
> Communication-Signal Recognition* (Research Article, *Electronics*, MDPI).
> Two deterministic errors are analyzed independently: repeat-versus-tile
> mixture-SNR labels and PIT slot-anchored source membership. The historical
> 0.625 routed AUROC is an artifact demonstration, not a detection result.
> Current global AUROCs are 0.508 (oracle-SNR routing) and 0.514 (blind
> routing); the paired same-mixture prototype statistic is 0.556
> [0.539, 0.574]. Small scorer- and class-dependent margins are statistically
> resolved, but the evaluated operating points remain non-deployable.
> `dump_identity_scores.py` certifies score–sample identity with stable source
> IDs, waveform hashes and raw PIT head mappings; `identity_audit.json`
> records the checks and checkpoint/script hashes. Full result history and
> exact commands are in `EXPERIMENT_LOG.md`.
> **Backbone:** Paper 1's C-SE CNN + per-source ModulationHead, 69K params;
> a 364K strong control and a same-batch-size control are also included.

---

## What this paper adds

Existing SC-BSS literature assumes both sources come from a fixed modulation set known at training time. **This paper** relaxes that assumption:

- **Closed-set training:** the separation backbone and the per-source modulation head are trained only on the 4 *known* modulations — BPSK, QPSK, 8PSK, 16QAM.
- **Open-set test:** at inference, the model must (a) still separate two overlapping signals, (b) correctly identify each source's modulation if known, and (c) flag each source as *unknown* if it belongs to a modulation the model has never seen.

Unknown modulations used in this paper:
- **64QAM** — higher-order extension of the known PSK-QAM family
- **π/4-DQPSK** — differential QPSK with phase rotation
- **MSK** — continuous-phase FSK (reuses paper1's generator)
- **OFDM-QPSK** — multi-carrier modulation (IFFT of QPSK subcarriers + CP)

We propose **per-source** open-set detection (each separated source gets its own OOD score), as opposed to mixture-level OOD used in prior work.

### OOD scoring methods
1. **Energy score** — `-logsumexp(logits/T)` baseline (ODIN-style).
2. **Prototype distance** — distance from each per-source embedding to the nearest known-class prototype.
3. **VOS** — Virtual Outlier Synthesis; min distance to extrapolated virtual outliers (Du et al., ICLR 2022).

**Current key finding:** under identity-certified, truth-anchored labels,
no evaluated post-hoc scorer gives deployable *pooled* discrimination.
Global AUROC is 0.508 with oracle-SNR routing and 0.514 with independently
validated waveform-only SNR routing. Mixture-clustered intervals resolve
small positive embedding margins and inverted logit scores; per-unknown-class
results show substantial scorer-dependent heterogeneity. A paired
same-mixture prototype statistic of 0.556 rises to 0.684 in the matched
oracle-source control. The earlier 0.625 value was produced by the
repeat-versus-tile SNR-labeling bug; the intermediate 0.498 result still
carried the PIT label-swap problem. The frozen SNR router is retained only
as an audit object, not as a validated deployment policy.

---

## Project structure

```
paper3_open_set/
├── README.md                  # this file
├── run.sh                     # one-shot training + evaluation pipeline
├── config.py                  # central hyperparameters
├── data_generator_extended.py # paper1 base + 3 new modulations + open-set protocols
├── models.py                  # OpenSetCSE (C-SE backbone + ModulationHead)
├── losses.py                  # pit_multi_task_loss (joint SI-SDR + CE, PIT-aligned)
├── ood_scores.py              # energy / prototype / VOS scoring
├── open_set_metrics.py        # AUROC / AUPR / FPR@95 / OSCR
├── train.py                   # training loop with TensorBoard (+ --loss_lambda_center ablation)
├── evaluate.py                # 4-part evaluation (closed-set, OOD, per-SNR, per-mod)
├── ensemble_analysis.py       # legacy SNR-routed ensemble + noise sensitivity (frozen audit rule)
├── make_figs.py               # regenerate paper figures from results/*.npz
├── audit_labels.py            # eight label-array checks (necessary but not an identity proof)
├── identity_utils.py          # stable source IDs and waveform/checkpoint SHA-256 helpers
├── dump_identity_scores.py    # identity-certified six-scorer dumps + TA/paired comparisons
├── eval_alignment_identity_bootstrap.py  # paired-mixture CIs for the 2x2 effects
├── eval_blind_snr_ta.py       # fully TA blind mixture-SNR routing and order selection
├── eval_unknown_classes_ta.py # six scorers per unknown class + clustered CIs
├── run_review5_eval.sh        # server identity, multi-test and oracle evaluation queue
├── run_electronics_revision.sh # Electronics experiments, including the bs8 control
├── toy_gaussian_confound.py   # domain-free analytical toy for Corollary 1 (no separator/signal/detector)
├── make_fig_pit_label_anchor.py  # PIT label-anchoring schematic (Letter Fig. 3)
├── run_center_loss.sh         # center-loss ablation (5 seeds, negative result)
├── run_embed_dim_ablation.sh  # embedding-dim ablation (16/32/128 × 3 seeds)
├── figures/                   # generated paper figures (pdf + png)
├── checkpoints/               # training outputs
├── runs/                      # TensorBoard logs
├── results/                   # evaluation outputs (CSV + JSON + .npz)
└── utils.py → ../paper1_cnn_se/utils.py  # symlink for SI-SDR / SDR / SIR metrics
```

---

## Quick start

```bash
# 0. Install dependencies (from the repository root)
pip install -r requirements.txt

# 1. Smoke test the pipeline (1 epoch, tiny dataset)
cd paper3_open_set
bash run.sh smoke

# 2. Single-seed full training + evaluation
bash run.sh 1

# 3. Full 5-seed run
bash run.sh

# 4. One-click label audit on any score dump (Letter protocol item (i))
python audit_labels.py                          # audits the truth-anchored dump (passes)
python audit_labels.py --dump results/archive_buggy_snr_labels/<dump>.npz  # archived buggy dumps fail
```

Electronics reproduction (existing checkpoints/dumps; no retraining):

```bash
python dump_identity_scores.py --seeds 42,43,44,45,46
python eval_blind_snr_ta.py
python eval_unknown_classes_ta.py
python eval_alignment_identity_bootstrap.py
python eval_multiseed_ta.py
cd ../paper3/electronics && bash build.sh && bash build.sh cover
```

Electronics upload files are in `../paper3/electronics/submission/`:
`main.pdf`, `cover_letter.pdf`, `Electronics_main_source.zip` and
`Electronics_figures.zip`. The four approximately 600-dpi PNG originals are in
`submission/figures/`; the source ZIP has been verified by standalone recompilation.

### Manual steps

```bash
# Train
python train.py --epochs 100 --batch_size 16 --seed 42

# Evaluate a trained checkpoint
python evaluate.py --checkpoint checkpoints/openset_cse_..._best.pt
```

### Hyperparameter reference (defaults in `config.py`)

| Flag | Default | Notes |
|---|---|---|
| `--hidden` | 32 | C-SE hidden channels (try 16 for "smaller" variant) |
| `--layers` | 4 | C-SE residual blocks |
| `--embed_dim` | 64 | Per-source embedding size for Prototype/VOS |
| `--loss_alpha` | 1.0 | CE vs SI-SDR weighting in joint loss |
| `--epochs` | 100 | |
| `--batch_size` | 16 | |
| `--lr` | 1e-3 | |

---

## Training data

- The training set (`CommBSSOpenSetDataset`) only emits the 4 known modulations (BPSK, QPSK, 8PSK, 16QAM) at SNR ∈ [-5, 20] dB, ~2000 samples per training run.
- Validation is held out from the same pool, 400 samples, seed+1000.
- **Unknown modulations never appear during training**, per the design decision "只用已知 4 类训练 head".

## Test data

Three protocols exposed by `CommBSSOpenSetTestDataset`:

| Protocol | Source 1 | Source 2 | Use case |
|---|---|---|---|
| `kk` | known | known | Closed-set sanity |
| `ku` | known | unknown | **Core novel scenario**: per-source OOD detection |
| `uu` | unknown | unknown | Extreme OOD stress test |

Each protocol uses a fixed deterministic seed (`seed=99999`) and a per-SNR sample count (`--n_per_snr` / `--n_per_snr_uu`).

---

## Evaluation outputs

`python evaluate.py --checkpoint <best.pt>` writes to `results/`:

| File | Contents |
|---|---|
| `<run_name>_summary.json` | Closed-set SI-SDR, per-class accuracy, per-SNR breakdown; OOD AUROC/AUPR/FPR@95/OSCR for each of energy / prototype / vos |
| `<run_name>_ood_scores.npz` | Raw per-sample OOD scores for all 3 methods (known + unknown pools) + raw embeddings + prototypes; useful for t-SNE / paper figures |

---

## Reproducibility

- The 11 headline checkpoints are publicly available under `checkpoints/`: five baseline models (seeds 42--46), three matched-batch-size baseline controls and three strong-backbone controls (seeds 42--44). Their SHA-256 values are recorded in `results/identity_audit*.json` and every released checkpoint matches its audit record.
- Per-seed checkpoints saved as `<run_name>_<seed>_best.pt`.
- Training logs (TensorBoard) under `runs/<run_name>/`.
- See `EXPERIMENT_LOG.md` (symlink, once written) for the canonical run log with exact commands and per-seed numbers.

---

## Design decisions (summary)

| Decision | Choice | Rationale |
|---|---|---|
| Unknown modulation set | 64QAM / π/4-DQPSK / MSK / OFDM-QPSK | Diverse: same family, differential, continuous-phase, multi-carrier |
| OOD scoring methods | Prototype + VOS (main); Energy (ablation) | Prototype = metric learning baseline; VOS = strong SOTA |
| Backbone | C-SE (Paper 1) | Smallest, fastest iteration for validating the open-set concept |
| Training data | Only the 4 known modulations | Avoids leaking OOD knowledge; tests true open-set generalization |

---

## Related code

- `paper1_cnn_se/` — Paper 1 (C-SE for SC-BSS); shared `data_generator.py`, `utils.py`
- `paper2_dp_mamba/` — Paper 2 (CDP-Mamba); symlinks the same shared files
- `paper1/website/`, `paper2/website/` — Single-page visualization sites

The OpenSetCSE backbone mirrors Paper 1's ComplexLightweightSepNet (same complex-conv + SE recipe) but adds a per-source modulation head for OOD scoring. The head is shared across sources (permutation-invariant training).