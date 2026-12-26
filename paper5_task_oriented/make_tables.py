"""Paper 5 — generate LaTeX tables from the saved formal evaluations.

The main S2 tables read results/review1_10seed_summary.json, which strictly
requires six complete ten-training-seed configurations. The original S2
summary supplies only the frozen mixture baseline and single-seed config
(e). The complete temperature grid retains five-seed rows where no expanded
control was run. S1, S3, oracle, receiver, and source-accounting tables use
their respective saved summaries.

Outputs are written to ../paper5/tables/. The main outputs are the S2
configuration matrix, eight pooled primary effects with exact/Holm tests,
per-K paired intervals, temperature/Gray-bit controls, and receiver/source
controls. flatten_main() then regenerates main_flat.tex from main.tex.
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
TABLES = os.path.normpath(os.path.join(HERE, '..', 'paper5', 'tables'))

EVAL_PREFIX = 'eval_slot_h64_l4_k13_bs16_lr0.001_'
# Ablation rows: (row label, results dir, run suffix, lambda_ser, sigma^2).
# lambda_ser / sigma^2 are the training hyperparameters (train.py CLI);
# the main 'ser' control uses the defaults lambda_ser=1.0, ser_sigma2=0.1.
ABL_ROWS = [
    ('sisdr (control)', 's2', 'sisdr_s42', 0.0, '--'),
    ('ser (control)', 's2', 'ser_s42', 1.0, 0.1),
    ('ser, $\\lambda_{\\mathrm{ser}}{=}0.3$', 's2_abl', 'ser_l0.3_s42', 0.3, 0.1),
    ('ser, $\\lambda_{\\mathrm{ser}}{=}3.0$', 's2_abl', 'ser_l3.0_s42', 3.0, 0.1),
    ('ser, $\\sigma^2{=}0.05$', 's2_abl', 'ser_s0.05_s42', 1.0, 0.05),
    ('ser, $\\sigma^2{=}0.2$', 's2_abl', 'ser_s0.2_s42', 1.0, 0.2),
]


def mean_std(vals):
    return float(np.mean(vals)), float(np.std(vals))


def ms(blk, key, fmt='{:.4f}', n1=False):
    """'mean +- std' cell; n1=True reports the bare mean with a dagger.
    A signed format (e.g. '{:+.2f}') applies the sign to the mean only."""
    m, s = blk[key]['mean'], blk[key]['std']
    std_fmt = fmt.replace('+', '')
    if n1:
        return fmt.format(m) + '$^{\\dagger}$'
    return fmt.format(m) + ' $\\pm$ ' + std_fmt.format(s)


def write(name, tex):
    path = os.path.join(TABLES, name)
    with open(path, 'w') as fh:
        fh.write(tex)
    print(f'--- {name} ' + '-' * max(0, 60 - len(name)))
    print(tex)
    return path


# ---------------------------------------------------------------- table (a)
def tab_s2_main(summary, legacy):
    rows = []
    for key, lab in (('sisdr', '(a) SI-SDR'),
                     ('mse', '(b) MSE'),
                     ('ser', '(c) soft-SER'),
                     ('ser_mse', '(d) soft-SER + MSE')):
        b = summary[key]
        assert b['n_seeds'] == 10 and not b['missing_seeds']
        overall = {'ser': b['overall']['ser_matched'],
                   'ber': b['overall']['ber_matched'],
                   'count_acc': b['count_acc'],
                   'halluc_rate': b['overall']['hallucinated_slot_fraction']}
        rows.append(
            f"{lab} & {ms(b, 'si_sdri_db', '{:+.2f}')} & {ms(overall, 'ser')}"
            f" & {ms(overall, 'ber')} & {ms(overall, 'count_acc', '{:.3f}')}"
            f" & {ms(overall, 'halluc_rate', '{:.3f}')} \\\\")
    b = legacy['pureser']
    assert b['n'] == 1
    rows.append(
        f"(e) pure soft-SER & {ms(b, 'si_sdri', '{:+.2f}', True)}"
        f" & {ms(b, 'ser', n1=True)} & {ms(b, 'ber', n1=True)}"
        f" & {ms(b, 'count_acc', '{:.3f}', True)}"
        f" & {ms(b, 'halluc_rate', '{:.3f}', True)} \\\\")
    base = legacy['baseline']
    rows.append(
        f"Mixture (no separation) & -- & {base['ser']:.4f} & {base['ber']:.4f}"
        f" & -- & -- \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{S2 main matrix (slot architecture, $K\\in\\{{1,2,3\\}}$). Configs (a)--(d) use ten independent training seeds (42--51; mean $\\pm$ population std); (e) is a single-seed exploratory probe. SER/BER are matched-pair values from the predicted-$K$ end-to-end path; Table~\\ref{{tab:s2_effects}} gives paired effects, intervals, and multiplicity-adjusted tests. The task term changes occupancy gating and hallucinated slots, but these changes do not imply improved source recovery or pooled decisions. Configs (a)--(e) are defined in Section~\\ref{{sec:configs}}. $^{{\\dagger}}$single seed ($n{{=}}1$), no std.}}
\\label{{tab:s2_main}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\scriptsize
\\begin{{tabular}}{{l r r r r r}}
\\toprule
Config & SI-SDRi (dB) & Matched SER & Matched BER & Count acc. & Halluc. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_s2_effects(summary):
    pairs = [('c_vs_a', '(c) vs.\\ (a)'),
             ('c_vs_b', '(c) vs.\\ (b)'),
             ('d_vs_b', '(d) vs.\\ (b)'),
             ('d_vs_a', '(d) vs.\\ (a)')]
    rows = []
    for key, label in pairs:
        for metric, metric_label in (('ser_matched', 'SER'),
                                     ('ber_matched', 'BER')):
            r = summary[f'{key}__{metric}__pooled']
            assert r['n_seeds'] == 10
            delta = 100 * r['delta_mean']
            lo, hi = (100 * x for x in r['student_t_ci95'])
            rows.append(
                f"{label} & {metric_label} & ${delta:+.3f}\\ [{lo:+.3f},{hi:+.3f}]$"
                f" & {r['n_positive']}/{r['n_negative']}"
                f" & {r['exact_signflip_p']:.4f}"
                f" & {r['holm_p_main_pooled']:.4f}"
                f" & {100 * r['mde80_normal_approx']:.3f} \\\\")
        rows.append('\\addlinespace[2pt]')
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Ten-seed paired primary effects for S2. For ``X vs.\\ Y'', $\\Delta={{\\rm metric}}(Y)-{{\\rm metric}}(X)$ in percentage points, so positive favours X. Brackets give the 95\\% Student-$t$ interval over the ten paired training-seed effects; $+/-$ counts seeds with favourable/unfavourable effects. Exact two-sided sign-flip $p$ values enumerate $2^{{10}}{{=}}1024$ sign assignments. $p_{{\\rm Holm}}$ corrects jointly over all eight pooled entries. Only (d) vs.\\ (a) SER survives that correction, at $0.0469$, and is therefore a borderline adverse result. MDE80 is an observed-SD normal approximation at 80\\% power and two-sided $\\alpha=0.05$, reported only as a post-hoc precision diagnostic. Raw per-seed pairs and seed-bootstrap sensitivity intervals are in the released summary JSON.}}
\\label{{tab:s2_effects}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\scriptsize
\\begin{{tabular}}{{l l r r r r r}}
\\toprule
Contrast & Metric & $\\Delta$ [95\\% CI] (pp) & $+/-$ & $p$ & $p_{{\\rm Holm}}$ & MDE80 (pp) \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


# ---------------------------------------------------------------- table (b)
def tab_s2_ablation():
    rows = []
    for lab, sub, suffix, lam, sig in ABL_ROWS:
        with open(os.path.join(RES, sub, EVAL_PREFIX + suffix + '.json')) as fh:
            d = json.load(fh)
        sep = d['separation']
        occ = d['counting']['occupancy']['overall_acc']
        sig_s = f"{sig:.2f}".rstrip('0').rstrip('.') if sig != '--' else '--'
        lam_s = '--' if lam == 0.0 else f"{lam:g}"
        rows.append(
            f"{lab} & {lam_s} & {sig_s} & {sep['si_sdri']:+.2f}"
            f" & {sep['ser_comp']:.4f} & {sep['ber_comp']:.4f}"
            f" & {occ:.3f} & {sep['halluc_rate']:.3f} \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{S2 ablation of the soft-demodulation loss weight $\\lambda_{{\\mathrm{{ser}}}}$ and the soft-decision Gaussian width $\\sigma^2$ (single seed 42, slot architecture). Neither knob shows a dose--response on compensated SER/BER --- all values remain within $\\approx\\!0.005$ of the controls --- while larger $\\lambda_{{\\mathrm{{ser}}}}$ monotonically improves occupancy accuracy and reduces hallucination, at the cost of SI-SDRi. Counting metrics use the occupancy route.}}
\\label{{tab:s2_ablation}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{l r r r r r r r}}
\\toprule
Config & $\\lambda_{{\\mathrm{{ser}}}}$ & $\\sigma^2$ & SI-SDRi (dB) & SER & BER & Occ.\\ acc. & Halluc. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


# ---------------------------------------------------------------- table (c)
def tab_s3(s3_v2, s3_v1):
    pv2, pv1 = s3_v2['paired'], s3_v1['paired']

    def row(label, ser_list, ber_list, base=False):
        if base:
            return f"{label} & {ser_list:.4f} & {ber_list:.4f} \\\\"
        sm, ss = mean_std(ser_list)
        bm, bs = mean_std(ber_list)
        return (f"{label} & {sm:.4f} $\\pm$ {ss:.4f}"
                f" & {bm:.4f} $\\pm$ {bs:.4f} \\\\")

    b = s3_v2['baseline_k2']
    rows = [
        row('Mixture (no separation)', b['ser'], b['ber'], base=True),
        row('S2-ser waveform route', s3_v2['s2_routes_k2']['ser']['ser'],
            s3_v2['s2_routes_k2']['ser']['ber']),
        row('S3 waveform route (v2 model)', s3_v2['s3_waveform_k2']['ser'],
            s3_v2['s3_waveform_k2']['ber']),
        row('S3 joint head v1 (window mean)', s3_v1['s3_joint_k2']['ser'],
            s3_v1['s3_joint_k2']['ber']),
        row('S3 joint head v2 (learned strided conv)',
            s3_v2['s3_joint_k2']['ser'], s3_v2['s3_joint_k2']['ber']),
    ]
    body = '\n'.join(rows)
    d = pv2['joint_vs_s3waveform_SER']
    db = pv2['joint_vs_baseline_SER']
    d1 = pv1['joint_vs_s3waveform_SER']
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{S3 joint LLR head vs.\\ waveform routing, $K{{=}}2$ cell (5 seeds, mean $\\pm$ std; baseline is single-pass). The joint head performs worse than every reference: paired bootstrap gives $\\Delta$SER ${{=}}{d['delta']:+.4f}$ (95\\% CI $[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]$) for v2 vs.\\ the S3 waveform route and $\\Delta$SER ${{=}}{db['delta']:+.4f}$ ($[{db['ci95'][0]:+.4f}, {db['ci95'][1]:+.4f}]$) vs.\\ the mixture baseline --- all CIs far from 0 (v1: $\\Delta$SER ${{=}}{d1['delta']:+.4f}$ vs.\\ waveform). All CIs resample the five seed-mean differences, not symbols, and describe training-seed variability only. Both variants sit at the modulation-averaged chance level (SER $\\approx 0.73$, BER $\\approx 0.46$). Candidate failure causes: v1's boxcar averaging cancels the nominal $2000$\\,Hz carrier almost exactly (inferred from the architecture, not verified on features); v2's learned strided convolutions cannot recover burst-level carrier/phase blindly --- a controlled $K{{=}}1$ probe with oracle sync trains the same head to val SER $0.15$ vs.\\ $0.68$ under blind sync, but at $K{{=}}2$ even a frequency-oracle probe (per-source phase alignment is impossible for a mixture) reaches only $0.589$, worse than the mixture baseline ($0.561$): synchronisation alone is not sufficient under phase entanglement.}}
\\label{{tab:s3}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r}}
\\toprule
Route ($K{{=}}2$) & SER & BER (Gray) \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_s2_perk(contrasts):
    """Per-K paired effects from the strict ten-training-seed summary."""
    pairs = [('c_vs_a', '(c) vs.\\ (a)'),
             ('c_vs_b', '(c) vs.\\ (b)'),
             ('d_vs_b', '(d) vs.\\ (b)'),
             ('d_vs_a', '(d) vs.\\ (a)')]
    rows = []
    for name, label in pairs:
        for metric, metric_label in (('ser_matched', 'SER'),
                                     ('ber_matched', 'BER')):
            cells = []
            for k in (1, 2, 3):
                r = contrasts[f'{name}__{metric}__k{k}']
                assert r['n_seeds'] == 10
                delta = 100 * r['delta_mean']
                lo, hi = (100 * x for x in r['student_t_ci95'])
                cells.append(f"${delta:+.2f}\\ [{lo:+.2f},{hi:+.2f}]$; "
                             f"{r['n_positive']}/10")
            rows.append(f"{label} & {metric_label} & " + ' & '.join(cells)
                        + ' \\\\')
        rows.append('\\addlinespace[2pt]')
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{S2 per-$K$ decomposition of the four paired contrasts (ten training seeds). Each cell gives the mean paired difference [95\\% Student-$t$ CI] in \\textbf{{percentage points}} (positive favours the first-named configuration), followed by the number of seeds with a positive difference. These are secondary, structure-revealing analyses; the Holm family in Table~\\ref{{tab:s2_effects}} contains only the eight pooled main tests. $K{{=}}2$ BER gains persist for (c) vs.\\ (a)/(b) and (d) vs.\\ (b), whereas the (d) vs.\\ (a) interval crosses zero. All four $K{{=}}3$ SER contrasts are unfavourable in every seed. These opposing effects largely cancel under the approximately 1:2:3 matched-pair weighting; miss-penalised scores restore exact full-grid weights.}}
\\label{{tab:s2_perk}}
\\setlength{{\\tabcolsep}}{{2pt}}
\\scriptsize
\\begin{{tabular}}{{ll r r r}}
\\toprule
Contrast & Metric & $K{{=}}1$ & $K{{=}}2$ & $K{{=}}3$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_sir_sweep():
    """SIR sweep at fixed K=2 (results/sir_sweep/sir_sweep_summary.json,
    eval_sir_sweep.py; test seed 88888, 100 mixtures per (SIR, SNR) cell).
    Reports config (b) MSE (5 seeds) against the per-cell mixture baseline."""
    with open(os.path.join(RES, 'sir_sweep', 'sir_sweep_summary.json')) as fh:
        sw = json.load(fh)
    rows = []
    for sir in ('0.0', '5.0', '10.0', '20.0'):
        r = sw['configs']['mse']['rows'][sir]
        gap_pp = (r['baseline_ser'] - r['ser_mean']) * 100
        strong = '--' if r['ser_strong'] is None else f"{r['ser_strong']:.3f}"
        weak = '--' if r['ser_weak'] is None else f"{r['ser_weak']:.3f}"
        strong_ber = '--' if r.get('ber_strong') is None else f"{r['ber_strong']:.3f}"
        weak_ber = '--' if r.get('ber_weak') is None else f"{r['ber_weak']:.3f}"
        rows.append(
            f"{int(float(sir))} & {r['baseline_ser']:.4f}"
            f" & {r['ser_mean']:.4f} $\\pm$ {r['ser_std']:.4f}"
            f" & ${gap_pp:+.2f}$ & {r['si_sdri_mean']:+.1f}"
            f" & {strong} / {weak} & {strong_ber} / {weak_ber} \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{SIR sweep at fixed $K{{=}}2$ (mixing weights set to geometrically symmetric SIR levels about the training mean; independent test seed 88888, full SNR grid; config (b), 5 seeds). $\\Delta$ is baseline $-$ model in percentage points. The pooled SER falls with SIR, but so does the per-cell mixture baseline, and the gap never exceeds one point (crossing zero near $10$\\,dB, clearly negative at $20$\\,dB) while SI-SDRi holds --- the improvement is entirely the strong source's (SER $0.43 \\to 0.19$) as its interferer fades; the weak source degrades ($0.67 \\to 0.74$). The waveform--bit mismatch is not specific to $\\sir \\approx 0$\\,dB. Strong/weak BER splits expose the worst user group rather than hiding it in the pooled mean; the worst group is the larger of the two role means, not a per-burst maximum. Models are trained at $\\sir \\approx 0$\\,dB, so the $\\sir > 3.5$\\,dB rows are out-of-distribution.}}
\\label{{tab:sir_sweep}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{r r r r r r r}}
\\toprule
SIR (dB) & Baseline SER & (b) SER & $\\Delta$ (pp) & SI-SDRi (dB) & SER strong / weak & BER strong / weak \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_oracle_counterfactual():
    with open(os.path.join(RES, 'oracle_counterfactual.json')) as fh:
        data = json.load(fh)
    results = data['results']
    rows = []
    for attenuation in ('0', '3', '6', '10', '15', '20'):
        a = results[f'all_residual__{attenuation}']
        i = results[f'interference_only__{attenuation}']
        si_sdri = 0.0 if attenuation == '0' else a['si_sdri_db']
        rows.append(
            f"{attenuation} & {si_sdri:+.2f}"
            f" & {a['symbol_sinr_db']:.2f} & {a['ser']:.4f} & {a['ber']:.4f}"
            f" & {i['output_sir_db']:+.2f} & {i['symbol_sinr_db']:.2f}"
            f" & {i['ser']:.4f} & {i['ber']:.4f} \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Oracle residual-attenuation counterfactual on the main test grid (seed 99999; 4200 estimate--source pairs per row). The all-residual arm scales interference and noise together; the interference-only arm leaves the noise untouched. Output SIR is averaged over multi-source pairs only; symbol-grid SINR is computed from the known components after matched filtering. Perfect all-residual cancellation gives SER/BER $=0$; perfect interference cancellation with noise retained gives SER $=0.2012$ and BER $=0.0888$ over the full SNR grid. These genie outputs are counterfactual controls, not deployable separators.}}
\\label{{tab:oracle_counterfactual}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\scriptsize
\\begin{{tabular}}{{r r r r r r r r r}}
\\toprule
& \\multicolumn{{4}}{{c}}{{All residual attenuated}} & \\multicolumn{{4}}{{c}}{{Interference only attenuated}} \\\\
\\cmidrule(lr){{2-5}} \\cmidrule(lr){{6-9}}
Atten. & SI-SDRi & SINR & SER & BER & Output SIR & SINR & SER & BER \\\\
(dB) & (dB) & (dB) & & & (dB) & (dB) & & \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_receiver_controls():
    with open(os.path.join(RES, 'receiver_controls', 'summary.json')) as fh:
        data = json.load(fh)
    modes = data['summary']['mse']['modes']
    rows = []
    for mode, label in (('fixed', 'Fixed grid + burst phase (published)'),
                        ('timing', 'Genie timing search'),
                        ('phase', '33-symbol genie phase tracking'),
                        ('timing_phase', 'Timing search + phase tracking')):
        r = modes[mode]
        ser_m, ser_s = r['ser_mean_std']
        ber_m, ber_s = r['ber_mean_std']
        rows.append(f"{label} & {ser_m:.4f} $\\pm$ {ser_s:.4f}"
                    f" & {ber_m:.4f} $\\pm$ {ber_s:.4f} \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Receiver-robustness control on the five MSE-anchored slot separators (oracle-$K$ slot selection; identical Hungarian pairs in every row; full SNR/$K$ grid). Timing is selected by oracle waveform correlation. Phase tracking smooths the genie phase error over 33 symbols; direct per-symbol phase alignment is excluded because it would trivially reveal PSK reference decisions. Changes relative to the published fixed receiver are small, so receiver compensation does not explain the waveform--bit flatness in this model family.}}
\\label{{tab:receiver_controls}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r}}
\\toprule
Receiver & SER & BER \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_source_accounting():
    with open(os.path.join(RES, 'review1_source_accounting.json')) as fh:
        data = json.load(fh)
    summary = data['summary']
    rows = []
    for key, label in (('slot_mse', 'Slot MSE'),
                       ('specialist_mse', 'Specialist MSE'),
                       ('recursive_mse', 'Recursive MSE')):
        r = summary[key]['overall']
        rows.append(
            f"{label} & {r['source_detection_probability'][0]:.3f}"
            f" & {r['hallucinated_slot_fraction'][0]:.3f}"
            f" & {r['ser_matched'][0]:.4f}"
            f" & {r['ser_miss_penalised'][0]:.4f}"
            f" & {r['ber_miss_penalised'][0]:.4f} \\\\")
    for k in (1, 2, 3):
        r = summary['slot_mse']['per_k'][str(k)]
        rows.append(
            f"Slot MSE, $K={k}$ & {r['source_detection_probability'][0]:.3f}"
            f" & {r['hallucinated_slot_fraction'][0]:.3f}"
            f" & {r['ser_matched'][0]:.4f}"
            f" & {r['ser_miss_penalised'][0]:.4f}"
            f" & {r['ber_miss_penalised'][0]:.4f} \\\\")
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Source-level accounting on the main test grid (five seeds per architecture, means over seeds). Detection is the fraction of true sources assigned to an output slot; hallucinated fraction is unmatched selected slots divided by selected slots. Matched SER uses only assigned sources. Miss-penalised SER/BER additionally assigns an error rate of one to every missed source, a conservative accounting convention rather than a claim about a blind receiver. Recursive MSE's apparently low matched SER is a selection effect: its detection probability is only {summary['recursive_mse']['overall']['source_detection_probability'][0]:.3f}.}}
\\label{{tab:source_accounting}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r r r r}}
\\toprule
Model & Detection & Hallucinated & Matched SER & Miss-pen. SER & Miss-pen. BER \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_receiver_errors():
    with open(os.path.join(RES, 'review1_receiver_errors', 'summary.json')) as fh:
        data = json.load(fh)
    summary = data['summary']
    labels = {
        'fixed': 'No injected error',
        'cfo_-5Hz': 'CFO $-5$ Hz', 'cfo_-1Hz': 'CFO $-1$ Hz',
        'cfo_+1Hz': 'CFO $+1$ Hz', 'cfo_+5Hz': 'CFO $+5$ Hz',
        'phase_5deg': 'Phase $5^\\circ$', 'phase_15deg': 'Phase $15^\\circ$',
        'phase_30deg': 'Phase $30^\\circ$',
        'timing_1sample': 'Timing $+1$ sample', 'timing_2samples': 'Timing $+2$ samples',
        'timing_4samples': 'Timing $+4$ samples', 'timing_8samples': 'Timing $+8$ samples',
    }
    rows = []
    for mode, label in labels.items():
        r = summary[mode]
        rows.append(f"{label} & {r['ser_mean_std'][0]:.4f} $\\pm$ {r['ser_mean_std'][1]:.4f}"
                    f" & ${r['delta_ser_vs_fixed_pp'][0]:+.2f}$"
                    f" & {r['ber_mean_std'][0]:.4f} $\\pm$ {r['ber_mean_std'][1]:.4f}"
                    f" & ${r['delta_ber_vs_fixed_pp'][0]:+.2f}$ \\\\")
    w = summary['waveform_metrics']
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Receiver-estimation-error controls at fixed $K{{=}}2$ (five MSE models, mean $\\pm$ population std). Slot selection and Hungarian pairs are fixed within each model; only the receiver changes. $\\Delta$ is the change from no injected error in percentage points, so positive is unfavourable. SI-SDRi is ${w['si_sdri_db'][0]:+.2f}\\pm{w['si_sdri_db'][1]:.2f}$ dB and output SIR is ${w['output_sir_db'][0]:+.2f}\\pm{w['output_sir_db'][1]:.2f}$ dB in every row by construction. The probes isolate receiver mismatch and are not an asynchronous-channel validation.}}
\\label{{tab:receiver_errors}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r r r}}
\\toprule
Injected receiver error & SER & $\\Delta$SER (pp) & BER & $\\Delta$BER (pp) \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_joint_em():
    with open(os.path.join(RES, 'review1_joint_em.json')) as fh:
        joint = json.load(fh)['summary']
    with open(os.path.join(RES, 's3', 'summary_s3.json')) as fh:
        s3 = json.load(fh)
    def old_route(config, metric):
        return float(np.mean(s3['s2_routes_k2'][config][metric]))
    rows = [
        f"Unseparated mixture & {joint['baseline_ser']:.4f} & {joint['baseline_ber']:.4f} \\\\",
        f"MSE separate-then-demodulate & {old_route('mse', 'ser'):.4f} $\\pm$ {np.std(s3['s2_routes_k2']['mse']['ser']):.4f} & {old_route('mse', 'ber'):.4f} $\\pm$ {np.std(s3['s2_routes_k2']['mse']['ber']):.4f} \\\\",
        f"Soft-SER separate-then-demodulate & {old_route('ser', 'ser'):.4f} $\\pm$ {np.std(s3['s2_routes_k2']['ser']['ser']):.4f} & {old_route('ser', 'ber'):.4f} $\\pm$ {np.std(s3['s2_routes_k2']['ser']['ber']):.4f} \\\\",
        f"S3 learned joint head v2 & {np.mean(s3['s3_joint_k2']['ser']):.4f} $\\pm$ {np.std(s3['s3_joint_k2']['ser']):.4f} & {np.mean(s3['s3_joint_k2']['ber']):.4f} $\\pm$ {np.std(s3['s3_joint_k2']['ber']):.4f} \\\\",
        f"Joint-EM constellation detector & {joint['ser']:.4f} & {joint['ber']:.4f} \\\\",
        f"Joint-EM PSK transition (separate metric) & {joint['differential_psk']['ser']:.4f} & {joint['differential_psk']['ber']:.4f} \\\\",
    ]
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Modulation-aware joint detection at fixed $K{{=}}2$ (1400 source pairs; learned routes mean $\\pm$ std over five seeds). Joint-EM estimates coupling coefficients and joint labels from the mixture without reading reference symbols. Coherent scores resolve source permutations and constellation symmetry only for evaluation; the last row is the adjacent-symbol PSK transition metric and is not directly comparable with the coherent rows or a differentially encoded transmitter. Joint-EM uses known carriers, modulation types, $K{{=}}2$, and a fixed grid, and its memoryless fit is not a proof of global optimality or a blind deployment result.}}
\\label{{tab:joint_em}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r}}
\\toprule
Route & SER & BER \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def tab_r24_bit_temperature(expanded):
    with open(os.path.join(RES, 'r24_summary.json')) as fh:
        summary = json.load(fh)['summary']
    configs = ['ser_s0.05', 'ser_s0.1', 'ser_s0.2', 'ser_s0.5',
               'ser_s1.0', 'ber_s0.1']
    if any(summary[c]['n_seeds'] != 5 for c in configs):
        raise ValueError('R2.4 table requires complete original five-seed results')
    expanded_names = {'ser_s0.1': 'ser', 'ser_s0.5': 'ser_s0.5',
                      'ber_s0.1': 'ber_s0.1'}
    rows = []
    for config in configs:
        r = summary[config]
        loss = 'Gray-bit CE' if r['loss_type'] == 'ber' else 'Symbol CE'
        if config in expanded_names:
            e = expanded[expanded_names[config]]
            n = e['n_seeds']
            assert n == 10 and not e['missing_seeds']
            si_sdri = e['si_sdri_db']
            ser = e['overall']['ser_matched']
            ber = e['overall']['ber_matched']
            count_acc = e['count_acc']
        else:
            n = 5
            si_sdri, ser, ber = r['si_sdri'], r['ser'], r['ber']
            count_acc = r['count_acc']
        rows.append(
            f"{loss} & {r['sigma2']:g} & {n}"
            f" & {si_sdri['mean']:+.2f} $\\pm$ {si_sdri['std']:.2f}"
            f" & {ser['mean']:.4f} $\\pm$ {ser['std']:.4f}"
            f" & {ber['mean']:.4f} $\\pm$ {ber['std']:.4f}"
            f" & {count_acc['mean']:.3f} $\\pm$ {count_acc['std']:.3f} \\\\")
    body = '\n'.join(rows)
    return f"""\\begin{{table*}}[!t]
\\centering
\\caption{{R2.4 temperature and bit-level-loss controls (mean $\\pm$ population std; $n$ independent training seeds). All rows use config (c): SI-SDR PIT without the MSE anchor, with $\\lambda_{{\\mathrm{{ser}}}}=1$. The $\\sigma^2=0.1$ symbol-CE, $\\sigma^2=0.5$, and Gray-bit arms have ten seeds; the remaining temperature rows retain five seeds as auxiliary evidence. Gray-bit CE marginalises constellation posteriors using the same Gray mapping as evaluation BER. Ten-seed paired effects for the two expanded controls are reported in the text.}}
\\label{{tab:r24}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\footnotesize
\\begin{{tabular}}{{l r r r r r r}}
\\toprule
Task loss & $\\sigma^2$ & $n$ & SI-SDRi (dB) & SER & BER & Occupancy acc. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


def flatten_main():
    source = os.path.normpath(os.path.join(HERE, '..', 'paper5', 'main.tex'))
    target = os.path.normpath(os.path.join(HERE, '..', 'paper5', 'main_flat.tex'))
    output = []
    with open(source) as fh:
        for line in fh:
            marker = line.strip()
            if marker.startswith('\\input{tables/') and marker.endswith('}'):
                name = marker[len('\\input{tables/'):-1]
                with open(os.path.join(TABLES, name + '.tex')) as table_fh:
                    output.append(table_fh.read())
            else:
                output.append(line)
    with open(target, 'w') as fh:
        fh.write(''.join(output))
    print(f'Flattened {source} -> {target}')


def main():
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(RES, 'review1_10seed_summary.json')) as fh:
        ten_seed = json.load(fh)
    assert not ten_seed['design']['partial_output']
    assert all(r['n_seeds'] == 10 and not r['missing_seeds']
               for r in ten_seed['summary'].values())
    with open(os.path.join(RES, 's2', 'summary_s2.json')) as fh:
        legacy = json.load(fh)
    with open(os.path.join(RES, 's3', 'summary_s3.json')) as fh:
        s3_v2 = json.load(fh)
    with open(os.path.join(RES, 's3_v1_meanpool', 'summary_s3.json')) as fh:
        s3_v1 = json.load(fh)

    write('tab_s2_main.tex', tab_s2_main(ten_seed['summary'], legacy))
    write('tab_s2_effects.tex', tab_s2_effects(ten_seed['contrasts']))
    write('tab_s2_ablation.tex', tab_s2_ablation())
    write('tab_s2_perk.tex', tab_s2_perk(ten_seed['contrasts']))
    write('tab_s3.tex', tab_s3(s3_v2, s3_v1))
    write('tab_sir_sweep.tex', tab_sir_sweep())
    write('tab_oracle_counterfactual.tex', tab_oracle_counterfactual())
    if os.path.exists(os.path.join(RES, 'receiver_controls', 'summary.json')):
        write('tab_receiver_controls.tex', tab_receiver_controls())
    if os.path.exists(os.path.join(RES, 'review1_source_accounting.json')):
        write('tab_source_accounting.tex', tab_source_accounting())
    if os.path.exists(os.path.join(RES, 'review1_receiver_errors', 'summary.json')):
        write('tab_receiver_errors.tex', tab_receiver_errors())
    if os.path.exists(os.path.join(RES, 'review1_joint_em.json')):
        write('tab_joint_em.tex', tab_joint_em())
    if os.path.exists(os.path.join(RES, 'r24_summary.json')):
        write('tab_r24.tex', tab_r24_bit_temperature(ten_seed['summary']))
    print(f'\nAll tables written to {TABLES}')
    flatten_main()


if __name__ == '__main__':
    main()
