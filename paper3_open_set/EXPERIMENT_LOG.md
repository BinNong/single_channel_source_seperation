

## 2026-12-25 — Electronics submission-compliance revision and upload bundle

The official Electronics instructions and MDPI AI policy were checked before
submission. `paper3/electronics/main.tex` now states the actual computational
environment (Python 3.12.3, PyTorch 2.4.0, CUDA 12.1). The author-specified
AI disclosure limits AI use to language polishing/standardization and checks
of experimental-data correctness. It explicitly attributes the research idea,
manuscript drafting, experimental design, experimental engineering and
implementation, and conclusion analysis to the human authors. Prompt categories
and final-revision tool versions are included (Claude Code 2.1.318; Kimi Code
2.10.1). The cover letter contains the same disclosure scope. No experimental
values changed.

Related work now includes Zhang and Wan (IEEE JIOT 2025), Niu et al.
(Electronics 2025) and Lu et al. (ACM Computing Surveys, DOI 10.1145/3760390).
The bibliography has 20 cited entries in exact first-appearance order, no
uncited entries, corrected Li et al. authorship, and verified DOI additions.
All 13 bibliography DOIs are now explicit `\url` hyperlinks and were recovered
as clickable targets from the built PDF; the SSRN DOI is registered in
Crossref. The submission template's fake `electronics1010000` DOI target was
replaced by the truthful text `DOI assigned after acceptance` linked only to
the DOI resolver root. The separate automatic bottom-right DOI footer was
suppressed by overriding the first-page `plain` style in `main.tex`, leaving
the official class file untouched. The cover letter was shortened and now scopes the
matched-oracle result as a combined interference/noise/input-context intervention.

Final local deliverables in `paper3/electronics/submission/`:

- `main.pdf` (20 pages) and `cover_letter.pdf` (1 page);
- `Electronics_main_source.zip` (15 source/image files, no local `texmf/`);
- `Electronics_figures.zip` (four PNG figures at approximately 600 dpi);
- `figures/Figure_1.png` through `Figure_4.png` as separate upload originals.

The source ZIP was extracted into a clean temporary directory and recompiled
successfully with two pdflatex passes (20 pages, no unresolved references).
Both ZIPs pass CRC checks and contain no AppleDouble files. The public GitHub
release includes the 11 headline checkpoints downloaded from the training
server; every checkpoint matches its SHA-256 value in `identity_audit*.json`.
Remaining external actions are SSRN correction/DOI-license disclosure and
author-controlled submission-system metadata/reviewer entries.

## 2026-12-21 — Review-5 identity certification, full factorial CIs and matched-bs8 control

`paper3/review5.md` reviews the 17-page Electronics version. The revision
addresses its six major comments with executed checks and new controls, not
only wording changes.

### Identity-certified final results

`evaluate._collect_predictions` and `odin_dump.collect_odin` now return the
PIT swap map. `identity_utils.py` creates stable
`ts<seed>:<protocol>:m<index>:s<1|2>` IDs and SHA-256 waveform hashes.
`dump_identity_scores.py` stores raw-head-to-source maps beside embeddings,
logits and all six scores, then recomputes and compares the existing TA, ODIN,
reference and paired arrays (tolerance 1e-4). Server queue:

```bash
bash run_review5_eval.sh
```

All five baseline and all three strong models pass with maximum absolute
difference 0. Baseline ku swap fractions are 0.4933--0.5022 (mean 0.4979);
strong range 0.4985--0.5179. Outputs: `identity_audit.json`,
`identity_audit_strong_h64_l6.json` and per-model `*_identity_scores.npz`.
The bs8 control also passes bit-identically (`identity_audit_baseline_bs8.json`).
This directly excludes the score-permutation/content-swap faults that survive
the original 8/8 label checks.

`eval_oracle_mixture.py` now also stores source IDs, hashes and selected-head
maps. Its exact procedure is: pass each individual true source through the
full two-output network, select the candidate head with higher SI-SDR to that
source, and use identical processing for reference and test. The nominal SNR
is only a grouping label after cleaning; the intervention also changes the
single-source input context. All baseline/strong oracle metrics reproduce:
baseline Mahalanobis weighted 0.7822 and paired prototype 0.6844; strong
0.8152 and 0.7919.

### Four fully TA test realizations

`eval_multiseed_ta.py` now uses `_refpool_ta.npz` (the earlier version used
TA test pools but the old reference labels), checks ordinary/ODIN PIT maps,
and writes `multiseed_identity_ts<seed>.npz`. Canonical 99999 reproduces all
six scorer/routed values in `protocol_split_ta.json` exactly. Every test seed
uses 3360 mixtures, the same seven SNR bins, fixed reference 88888 and the
same frozen checkpoints (no retraining). Routed weighted AUROC (mean +/- std):

- 99999: 0.5077 +/- 0.0262
- 100001: 0.4990 +/- 0.0247
- 100002: 0.5056 +/- 0.0282
- 100003: 0.5153 +/- 0.0260
- three extra realizations pooled: 0.5066 +/- 0.0272

Output: `multiseed_test_ta.json` plus four identity manifests.

### Identity-certified 2x2 bootstrap and per-class CIs

`eval_alignment_identity_bootstrap.py` reconstructs both PIT pool variants
from the recorded swap map and applies repeat-wise SNR labels only after
resampling. The same mixture sets are shared by all cells/seeds/scorers.
A smoke check initially exposed an incorrect unknown-SNR schedule in the new
script; after fixing it, every cell/scorer point estimate matches the original
`alignment_2x2.json` exactly (max deviation 0). Formal run: 1000 bootstrap
draws, output `alignment_2x2_identity_ci.json`.

Routed effects (estimate [95% CI]): SNR mismatch +0.10768 [0.09980, 0.11522],
PIT misanchoring -0.00498 [-0.01002, -0.00016], interaction -0.00217
[-0.00421, -0.00022]. All six individual scorers are now included in the
manuscript's cell table (mean +/- seed std) and effect table.

`eval_unknown_classes_ta.py` was extended from global to per-class weighted
AUROC intervals using the same 1000 whole-mixture draws. Table entries now
include all six scorers and 95% CIs for every unknown class. Example intervals:
pi/4-DQPSK Energy 0.598 [0.581,0.612], OFDM-QPSK Energy 0.264 [0.249,0.279],
MSK Mahalanobis 0.579 [0.562,0.597], OFDM-QPSK Prototype 0.572 [0.554,0.590].
Point estimates are unchanged.

### Matched batch-size control

Server command:

```bash
bash run_electronics_revision.sh bs8
```

Trains 69K/h32/l4 with batch size 8 on seeds 42--44, then runs TA dump,
protocol split, paired analysis and identity certification. Best epochs are
66/90/79; seeds 42 and 44 trigger early stopping, seed 43 completes 100 epochs.
Local final aggregation (also synchronized to the server):

```bash
../.venv_verify/bin/python compare_batch_controls.py
```

Output `batch_size_controls.json`. On the same three seeds:

- 69K/bs16: kk SI-SDR -0.830 +/- 0.012, closed-set 0.556 +/- 0.011,
  routed 0.502 +/- 0.028, paired prototype 0.555 +/- 0.014.
- 69K/bs8: kk SI-SDR -0.795 +/- 0.016, closed-set 0.556 +/- 0.021,
  routed 0.511 +/- 0.049, paired prototype 0.554 +/- 0.019.
- 364K/bs8: kk SI-SDR -0.312 +/- 0.009, closed-set 0.614 +/- 0.014,
  routed 0.497 +/- 0.023, paired prototype 0.524 +/- 0.022.

Matched-bs8 strong-minus-baseline paired prototype is -0.0300, 95% CI
[-0.0511,-0.0089] (5000 common-mixture draws). Batch size changes the 69K
mean routed/paired values by only +0.0087/-0.0010. Thus the stronger model's
OOD conclusion holds after controlling optimizer updates. This comparison
also corrected the old table's seed-scope mismatch: its baseline SI-SDR/closed
accuracy now uses seeds 42--44 (-0.830/0.556), not the five-seed -0.89/0.52.

### Manuscript and verification

`paper3/electronics/main.tex` now documents the identity implementation,
eight audit checks, four test seeds, oracle algorithm and its input-domain
limitation, full network/loss/epoch details, complete factorial cells/effect
CIs, six-scorer per-class CIs, and the three-model bs8 comparison. The paired
sign-flip test is explicitly two-sided with 5000 random flips and plus-one
correction. The conditional-confounding proposition is explicitly scoped to
the conditional null. Root and paper3 READMEs are synchronized to the current
Electronics title, results and reproduction commands.

Final builds: `bash build.sh` and `bash build.sh cover`. Main PDF 20 pp;
cover letter 1 pp. Visual checks cover factorial, multi-test, identity,
per-class and three-model tables plus the cover letter. No overfull boxes or
unresolved markers remain. The MDPI submission template's volume/article/DOI
fields remain official editor-assigned submission metadata.

## 2026-12-21 — Review-4 Electronics hardening: blind routing, per-class analysis and clustered CIs

`paper3/review4.md` reviews the older 36-page manuscript, not the Electronics
article. The current article already contained the exact 192/192/96 test
accounting, shared mixture-SNR definition, paired mixture bootstrap, stronger
backbone and matched-oracle controls. This follow-up closes the remaining
high-value gaps without any further training.

New CPU-only commands (run from `paper3_open_set/`):

```bash
../.venv_verify/bin/python eval_blind_snr_ta.py
../.venv_verify/bin/python eval_unknown_classes_ta.py
```

`eval_blind_snr_ta.py` regenerates every test mixture and verifies exact
score/mixture identity against all five TA dumps. Unlike the archived
`eval_estimated_snr_routing.py`, it does not approximate the ku PIT pairing.
Autocorrelation order is selected only on validation seed 77777 (1344
mixtures): L=128 minimizes validation RMSE (0.483 dB; L=32/64: 0.504/0.514).
On test seed 99999, L=128 RMSE is 0.472 dB (L=32/64: 0.516/0.505), with
kk/ku/uu RMSE 0.487/0.460/0.467 dB and 64-pair median/range 0.468/0.308--0.731.
The legacy frozen blind router gives weighted true-bin AUROC 0.5165 +/- 0.0253,
estimated-bin 0.5164 +/- 0.0253 and global pooled 0.5141 +/- 0.0140.
Oracle-SNR weighted sanity is 0.507657, matching `protocol_split_ta.json`.
Energy selection is 100/100/78.54/0/0/0/0% at -10/-5/0/5/10/15/20 dB;
only the true-0 dB bin changes decisions (21.46%). The old fully estimated
0.471 value is not carried forward because it used the pre-TA ku bijection
approximation. Outputs: `results/blind_snr_routing_ta.json`,
`results/blind_snr_estimates_ta.npz` and `results/electronics_blind_snr_ta.log`.

`eval_unknown_classes_ta.py` uses TA test pools and the disjoint TA reference
fit. Every unknown class has 672 sources (96 per SNR), and each known
modulation has 96 kk sources per SNR; no samples are filtered. Weighted AUROC
(mean +/- seed std) for Energy/MSP/Mahalanobis/Prototype is:
64QAM 0.435/0.369/0.474/0.457; pi/4-DQPSK 0.598/0.608/0.480/0.499;
MSK 0.430/0.381/0.579/0.543; OFDM-QPSK 0.264/0.216/0.583/0.572.
Prototype detection at the disjoint-reference 95% known threshold is only
0.040/0.042/0.058/0.115, respectively. Thus class/scorer heterogeneity is real
but does not provide a deployable operating point. Output:
`results/unknown_classes_ta.json` and `figures/fig_unknown_class_scores.pdf`;
the figure is synchronized to `paper3/electronics/figures/`.

The same script computes 1000 whole-mixture cluster-bootstrap draws stratified
by protocol and true SNR, shared across five training seeds and all scorers.
Global pooled AUROC 95% CIs are Energy [0.438,0.453], MSP [0.389,0.409],
ODIN [0.445,0.459], Mahalanobis [0.522,0.543], Prototype [0.515,0.535],
VOS [0.515,0.535], and oracle-SNR routed [0.503,0.514]. Prototype-minus-Energy
is 0.079 [0.064,0.093]. These CIs describe test-mixture sampling conditional
on the trained models; training variability remains the separate seed std.
Baseline all-source SI-SDR derived from `sep_quality.json` (averaging the two
slots, so ku membership labels cancel) is kk -0.881 +/- 0.087,
ku -0.929 +/- 0.082 and uu -1.034 +/- 0.078 dB.

Manuscript changes in `paper3/electronics/main.tex`: exact sample-accounting
table; explicit SNR_mix versus physical per-source SNR; complete RRC/channel/
OFDM/training parameters; scorer/ODIN/VOS/Mahalanobis implementation details;
explicit operating-metric definitions; legacy-only status of the 0 dB routing
boundary; independently validated blind routing; per-class table and score
distributions; global clustered CIs; protocol SI-SDR; and a disclosure that
SSRN abstract 7357277 (posted 2026-08-27) is superseded by the corrected
results. The SSRN platform itself has not been updated by the coding agent.
`run_electronics_revision.sh baseline` now includes both new analyses.

Verification: both scripts pass `py_compile`; final JSON alignment/count checks
pass; 1000-bootstrap output includes all six scorers plus routed. Main PDF is
17 pp and cover letter 1 pp after `bash build.sh` and `bash build.sh cover`.
Visual checks cover the sample, master, blind-SNR, per-class and strong-model
tables, the new figure, preprint disclosure and cover letter. No overfull
boxes or unresolved markers remain in the final PDFs.

## 2026-12-21 — Strong-backbone pipeline complete and integrated

All strong h64/l6 training and evaluation completed on the server (seeds
42--44, 100 epochs each). Final artifacts synchronized locally:

- `results/protocol_split_ta_strong_h64_l6.json`
- `results/paired_same_mixture_strong_h64_l6.json` and three raw NPZ files
- `results/oracle_mixture_strong_h64_l6.json`
- `results/paired_backbone_contrast.json` (new common-mixture contrast)

Headline (mean +/- seed std, three seeds): kk SI-SDR -0.3116 +/- 0.0092;
truth-anchored closed-set accuracy 0.6141 +/- 0.0144; routed weighted AUROC
0.4971 +/- 0.0233; prototype weighted AUROC 0.5304 +/- 0.0248; paired
prototype 0.5238 +/- 0.0216 (95% CI [0.5047,0.5419], sign-flip p=0.0090).
The strong oracle gives Mahalanobis weighted AUROC 0.8152 +/- 0.0442,
prototype weighted AUROC 0.7871 +/- 0.0458 and paired prototype 0.7919
+/- 0.0445; Energy/MSP remain inverted (0.2677/0.2411).

`../.venv_verify/bin/python compare_paired_backbones.py` evaluates strong
minus baseline on identical seeds 42--44 and identical mixtures, with one
common bootstrap index set shared by both backbones and all seeds (B=5000).
Prototype difference -0.0310, 95% CI [-0.0528,-0.0092]; VOS -0.0298
[-0.0526,-0.0072]; Mahalanobis -0.0347 [-0.0565,-0.0129]. Energy/MSP/ODIN
become less inverted (positive differences), but remain below chance.
Conclusion: stronger separation (SI-SDR -0.89 -> -0.312 dB) and closed-set
accuracy (0.52 -> 0.614) do not automatically improve post-hoc OOD detection.

The Electronics manuscript now includes the strong-backbone table and
paired contrast, the matched-oracle comparison, and revised abstract,
limitations and conclusion. Cover letter updated accordingly. Abstract 197
words; final PDF 13 pp; no TODO/TBD markers or unresolved text citations.
