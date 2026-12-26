# Paper 5: waveform-to-bit diagnosis in single-channel co-frequency separation

Self-contained implementation of **When Waveform Gains Do Not Reach Bits in Single-Channel Co-Frequency Separation: An Oracle-Controlled Diagnosis**. The variable-K benchmark, separator architectures and training code are included here; the low-level signal generator is the existing `paper1_cnn_se/data_generator.py` in this repository. No external dataset is required.

The paper distinguishes a learned waveform gain from an actual interference reduction. It provides a deterministic compensated SER/Gray-BER receiver, exact oracle residual-attenuation controls, receiver timing/phase controls, ten-seed primary task-loss comparisons, and five-seed auxiliary temperature/S3 studies. These are diagnostic controls, not deployable blind receivers.

## Setup

Use Python 3.10+ (the reported runs used Python 3.12.3, PyTorch 2.4.0 and CUDA 12.1). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Activate the environment before running the shell scripts below. They prefer the caller's Python and only use the lab server environment when it exists. All commands are run from `paper5_task_oriented/`.

## Quick verification

```bash
cd paper5_task_oriented
python soft_demod.py
python losses.py
bash run.sh smoke
bash run_r24_bit_temperature.sh smoke
```

The first two checks cover receiver parity, Gray-bit decisions and gradients. The two smoke runs perform real one-epoch training and small deterministic evaluations; they are wiring checks, not paper results. `PYTHON=/path/to/python` overrides the interpreter for the R2.4 script.

## Main experiments

Test seed **99999**; primary S2 training seeds **42--51** (other arms use 42--46 unless marked single-seed); **100 samples per SNR/K cell**. SNR is {-10,-5,0,5,10,15,20} dB and K is {1,2,3}; K=4 is counting-only. Each SNR/K cell uses four modulation combinations, giving 4200 evaluated source pairs for K<=3. The mixture baseline needs no checkpoint:

```bash
python ser_comp.py --n_per_cell 100 --out results/ser/baseline_ser_comp.json
```

### S1: fifteen learned separators

Generate the same three-architecture, five-seed MSE-anchored checkpoints used by S1 (100 epochs, 2000 training and 400 validation samples per epoch, batch 16, learning rate 0.001). The training RNG stream is identical to the original study; S2(b) reproduces the S1 slot evaluations bit-identically.

```bash
for arch in slot recursive specialist; do
  for seed in 42 43 44 45 46; do
    python train.py --arch "$arch" --epochs 100 --train_samples 2000 \
      --val_samples 400 --batch_size 16 --lr 1e-3 --seed "$seed" \
      --lambda_mse 1.0 --name mse
  done
done
bash run_ser_comp.sh 100
python make_s1_figs.py
python analyze_sir_evidence.py
```

To re-evaluate archived checkpoints instead, set `S1_CKPT_DIR=/path/to/checkpoints`. The evaluation command fails unless exactly 15 matching checkpoints are present. S1 recursive results use its matched subset; `python eval_matched_baseline.py` computes the corresponding paired mixture control.

### S2: task-oriented losses

```bash
bash run.sh                  # (a)--(d), five seeds
bash run.sh e                # single-seed task-only probe
bash run_ablations.sh        # single-seed temperature/dose probes
bash run_lambda_sweep.sh     # three-seed additive dose sweep
bash run_s3.sh               # five-seed joint-head experiment
python analyze_reviewer2.py
python analyze_s2_perk.py
```

S1/S2/specialist checkpoint basenames can be identical. S2(b) and additional-test-seed outputs are kept in separate result directories; see `run_testseed_robustness.sh` and `run_testseed_s2b_supplement.sh`.

### Oracle counterfactual and receiver controls

```bash
python eval_oracle_counterfactual.py       # no trained model required
python eval_receiver_controls.py           # five local MSE checkpoints
python make_oracle_counterfactual_fig.py
```

The counterfactual reconstructs the main test stream and exactly attenuates target/interference/noise components. The receiver audit requires `checkpoints/slot_h64_l4_k13_bs16_lr0.001_mse_s{42..46}_best.pt` from the S1/S2(b) training above. Direct per-symbol phase alignment is not a valid control: it can leak PSK decisions.

### Five-seed temperature and Gray-bit controls

```bash
bash run_r24_bit_temperature.sh all
```

This resumes missing runs and skips existing checkpoints/results. `FORCE=1` recomputes them; `SEEDS="42"` restricts a diagnostic subset. The script runs 20 new symbol-CE temperature models (sigma2 = 0.05, 0.2, 0.5, 1.0) and five Gray-bit models (sigma2 = 0.1), and reuses the existing five sigma2 = 0.1 soft-SER evaluations. Full evaluation requires all five seeds. `--allow_partial` in `aggregate_r24.py` is diagnostic only.

### Additional test populations and synchronisation probes

```bash
bash run_testseed_robustness.sh
bash run_testseed_s2b_supplement.sh
python analyze_reviewer2.py
python probe_sync_head.py
python probe_sync_head_k2.py
```

`S1_CKPT_DIR` also applies to the multi-test-seed S1 evaluation. The S2 sweep can be reproduced with `python eval_sir_sweep.py` followed by `python aggregate_sir_sweep.py`.

## Review 1: receiver, source-accounting and expanded-seed controls

The follow-up analysis separates matched-pair error rates from conservative
miss-penalised scores. Every missed true source contributes SER=BER=1 in the
latter; this is an accounting convention, not a blind-receiver performance
claim. Regenerate the source audit and the SIR power-group split with:

```bash
python eval_sir_sweep.py --configs mse --force
python aggregate_sir_sweep.py
python analyze_review1_accounting.py
```

`eval_sir_sweep.py` records strong/weak SER and BER. Worst-group values are
the larger strong/weak group mean, not a per-burst maximum. The joint-EM
baseline and receiver-mismatch probes are:

```bash
python eval_joint_em.py
python eval_receiver_errors.py
python make_joint_em_fig.py
python make_oracle_modulation_fig.py
```

Joint-EM uses known carriers, modulation types, K=2 and a fixed grid, but no
reference symbols during estimation. It is a memoryless multi-start fit, not
a proof of global optimality or a blind deployment result. Coherent scoring
resolves constellation symmetry only for evaluation; PSK transition scores
avoid that disambiguation but are not a differential-transmitter benchmark.
Receiver-error sweeps inject CFO, phase and timing errors while keeping model
outputs fixed; they are not asynchronous-channel validations.

The primary training matrix extends the four main configurations and two
R2.4 controls to ten training seeds (42--51), using five new independent
training seeds 47--51 with the original 100-epoch settings:

```bash
bash run_review1_10seed.sh all
# local interpreter override if needed:
PYTHON=../.venv_verify/bin/python bash run_review1_10seed.sh primary
PYTHON=../.venv_verify/bin/python bash run_review1_10seed.sh remaining
python aggregate_review1_10seed.py
```

New evaluations go to `results/review1_10seed/`; existing results for seeds
42--46 are reused. The strict aggregator requires all six arms and ten seeds;
`--allow_partial` is diagnostic only. Outputs include raw per-seed contrasts,
exact sign-flip tests, seed-bootstrap and Student-t intervals, Holm-adjusted
p-values for the eight pooled main contrasts, and an observed-SD precision
diagnostic. Independent replication means training seeds, not symbols or
test cells reused across those models.

The completed matrix contains all **30 new training runs and evaluations**
(seeds 47--51 for six configurations), plus the frozen seeds 42--46. In the
fair additive comparison (d) vs (b), the paired SER effect is **-0.1575
percentage points** (95% Student-t CI [-0.2747, -0.0403]; Holm p=0.1504),
and the BER effect is **+0.0077 points** (Holm p=0.8770). Only (d) vs (a)
SER survives the eight-test Holm correction, with an unfavourable -0.2190
point effect and adjusted p=0.0469. Per-K and R2.4 contrasts are secondary;
raw pairs, intervals and sign counts are saved in the summary.

## Rebuild reported tables and manuscript

The saved per-seed JSON files are under `results/`; full model retraining is needed only to regenerate model evaluations. Aggregation does not retrain:

```bash
python aggregate_results.py results/s2
python aggregate_r24.py
python aggregate_review1_10seed.py
python make_s1_figs.py
python make_s3_figs.py
python analyze_s2.py --ten-seed
python make_r24_fig.py
python make_oracle_counterfactual_fig.py
python make_tables.py
cd ../paper5
bash build.sh
bash build.sh flat
bash build.sh cover
cd ../paper5_task_oriented
python package_access_submission.py
```

The packaging command writes `paper5/access_submission/`, checks portal metadata,
and independently recompiles the flattened source ZIP. It also requires
`pdflatex`, `pdfinfo`, and `pdftotext`.

`paper5/tables/*.tex` and `paper5/main_flat.tex` are generated: do not edit them directly. `main_flat.tex` is the single-file upload source and has the same manuscript content as `main.tex`. `paper5/access_template/` preserves the official IEEE Access template dated 2026-05-13.

The exact historical command, configuration and result for each experiment are recorded in `EXPERIMENT_LOG.md`. The oracle-control results are `results/oracle_counterfactual.json` and `results/receiver_controls/summary.json`; the original temperature/Gray-bit grid is `results/r24_summary.json`, and the expanded primary analysis is `results/review1_10seed_summary.json`. The eight pooled primary tests use ten training seeds and Holm correction; MDE80 is only an observed-SD precision diagnostic. Unexpanded temperature arms, S1/S3 studies and marked probes retain their stated five- or single-seed scope.

## Scope

The reported conclusions apply to the tested short-burst, near-0 dB pairwise-SIR, synthetic, separate-then-demodulate regime. They do not establish a universal waveform-to-bit limit or cover stronger joint, coded, asynchronous, hardware-impaired or deployment-faithful receivers. Config (e) and dose probes remain single-seed; alternative bit mappings and joint temperature-weight tuning remain untested.
