"""Multi-start EM joint-constellation detection for fixed-K=2 mixtures.

The detector receives only the observed mixture, the two carrier frequencies,
and the two modulation types. It estimates complex coupling coefficients and
joint symbol labels by alternating least squares; no reference waveform or
reference symbols enter estimation. True sources are used only for scoring.
The matched-filter model is memoryless apart from the known inter-carrier
rotation, so this is a modulation-aware baseline, not a claim of globally
optimal joint ML reception or of blind carrier acquisition.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import config as C
from data_generator_vark import CommBSSVarKTestDataset, IDX_TO_MOD, MOD_TYPES
from ser_comp import GRAY_BITS, ref_labels_only, ser_comp_one
from utils import _get_constellation


def fit_em(y: np.ndarray, const1: np.ndarray, const2: np.ndarray,
           oscillator2: np.ndarray, n_restarts: int = 12,
           n_iter: int = 20, seed: int = 20261225) -> dict:
    """Fit y[n] = a1*c1[n] + a2*oscillator2[n]*c2[n]."""
    y = np.asarray(y, dtype=np.complex128)
    const1 = np.asarray(const1, dtype=np.complex128)
    const2 = np.asarray(const2, dtype=np.complex128)
    oscillator2 = np.asarray(oscillator2, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    scale = np.sqrt(np.mean(np.abs(y) ** 2) / 2) + 1e-12
    best = None
    for restart in range(n_restarts):
        if restart == 0:
            a1, a2 = scale + 0j, scale + 0j
        else:
            a1 = scale * np.exp(1j * rng.uniform(-np.pi, np.pi))
            a2 = scale * np.exp(1j * rng.uniform(-np.pi, np.pi))
        previous = np.inf
        iterations = 0
        for iteration in range(n_iter):
            residual = (y[:, None, None]
                        - a1 * const1[None, :, None]
                        - a2 * oscillator2[:, None, None]
                        * const2[None, None, :])
            distances = np.abs(residual) ** 2
            flat_indices = np.argmin(distances.reshape(len(y), -1), axis=1)
            labels1, labels2 = np.unravel_index(
                flat_indices, (len(const1), len(const2)))
            design = np.column_stack([
                const1[labels1], oscillator2 * const2[labels2]])
            (a1, a2), *_ = np.linalg.lstsq(design, y, rcond=None)
            iterations = iteration + 1
            fitted = design[:, 0] * a1 + design[:, 1] * a2
            objective = float(np.mean(np.abs(y - fitted) ** 2))
            if np.isfinite(previous) and \
                    abs(previous - objective) <= 1e-9 * (previous + 1e-12):
                break
            previous = objective
        residual = (y[:, None, None]
                    - a1 * const1[None, :, None]
                    - a2 * oscillator2[:, None, None]
                    * const2[None, None, :])
        distances = np.abs(residual) ** 2
        flat_indices = np.argmin(distances.reshape(len(y), -1), axis=1)
        labels1, labels2 = np.unravel_index(
            flat_indices, (len(const1), len(const2)))
        objective = float(np.min(distances.reshape(len(y), -1), axis=1).mean())
        if best is None or objective < best['objective']:
            best = {
                'labels': [labels1, labels2],
                'coefficients': [complex(a1), complex(a2)],
                'objective': objective,
                'iterations': iterations,
            }
    return best


def detect_mixture(mixture: np.ndarray, carriers: list[float], mods: list[int],
                   n_restarts: int, n_iter: int, seed: int) -> dict:
    from data_generator import rrc_filter

    mixture = np.asarray(mixture, dtype=np.complex128)
    n_symbols = C.SignalConfig.n_symbols
    sps = len(mixture) // n_symbols
    sample_rate = C.SignalConfig.sample_rate
    t = np.arange(len(mixture)) / sample_rate
    carrier1, carrier2 = float(carriers[0]), float(carriers[1])
    baseband = mixture * np.exp(-2j * np.pi * carrier1 * t)
    rrc = rrc_filter(C.SignalConfig.num_taps, C.SignalConfig.roll_off, sps)
    y = np.convolve(baseband, rrc, mode='same')[0::sps][:n_symbols]
    symbol_t = np.arange(n_symbols) * sps / sample_rate
    oscillator2 = np.exp(2j * np.pi * (carrier2 - carrier1) * symbol_t)
    mod1 = IDX_TO_MOD[int(mods[0])]
    mod2 = IDX_TO_MOD[int(mods[1])]
    return fit_em(y, _get_constellation(mod1), _get_constellation(mod2),
                  oscillator2, n_restarts=n_restarts, n_iter=n_iter, seed=seed)


def reference_labels(sample: dict, source_idx: int) -> np.ndarray:
    return ref_labels_only(
        sample['sources'][source_idx],
        mod_type=IDX_TO_MOD[int(sample['mods'][source_idx])],
        sample_rate=C.SignalConfig.sample_rate,
        n_symbols=C.SignalConfig.n_symbols,
        roll_off=C.SignalConfig.roll_off,
        num_taps=C.SignalConfig.num_taps,
        carrier_freq=float(sample['carriers'][source_idx]))


def _ring_order(mod_name: str) -> np.ndarray:
    const = _get_constellation(mod_name)
    return np.argsort(np.angle(const))


def score_labels(est: np.ndarray, ref: np.ndarray, mod_name: str) -> dict:
    """Score up to the unidentifiable constellation phase symmetry.

    The rotation is selected only for evaluation, never during detection.
    PSK also gets a differential score that needs no such disambiguation.
    """
    bits = GRAY_BITS[mod_name]
    candidates = []
    if mod_name in ('BPSK', 'QPSK', '8PSK'):
        order = _ring_order(mod_name)
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(len(order))
        est_ring, ref_ring = rank[est], rank[ref]
        for shift in range(len(order)):
            shifted = order[(est_ring + shift) % len(order)]
            candidates.append((float(np.mean(shifted != ref)),
                               float(np.mean(bits[shifted] != bits[ref])), shift))
        est_delta = (est_ring[1:] - est_ring[:-1]) % len(order)
        ref_delta = (ref_ring[1:] - ref_ring[:-1]) % len(order)
        differential = {
            'ser_differential': float(np.mean(est_delta != ref_delta)),
            'ber_differential': float(np.mean(
                bits[order[est_delta]] != bits[order[ref_delta]])),
        }
    else:
        const = _get_constellation(mod_name)
        for quarter_turn in range(4):
            shifted_const = const * np.exp(0.5j * np.pi * quarter_turn)
            mapping = np.argmin(
                np.abs(shifted_const[:, None] - const[None, :]), axis=1)
            shifted = mapping[est]
            candidates.append((float(np.mean(shifted != ref)),
                               float(np.mean(bits[shifted] != bits[ref])),
                               quarter_turn))
        differential = {}
    ser, ber, rotation = min(candidates, key=lambda item: (item[0], item[1]))
    return {'ser': ser, 'ber': ber, 'symmetry_rotation': rotation,
            **differential}


def score_detection(sample: dict, detection: dict) -> list[dict]:
    mods = [IDX_TO_MOD[int(m)] for m in sample['mods'][:2]]
    references = [reference_labels(sample, j) for j in range(2)]
    candidates = [(0, 1)]
    if sample['mods'][0] == sample['mods'][1]:
        candidates.append((1, 0))
    scored = []
    for order in candidates:
        pairs = [score_labels(detection['labels'][order[j]], references[j],
                              mods[j]) for j in range(2)]
        scored.append((float(np.mean([p['ser'] for p in pairs])), pairs, order)
        )
    _, pairs, order = min(scored, key=lambda item: (
        item[0], np.mean([p['ber'] for p in item[1]])))
    return [
        {'source_idx': j, 'detected_slot': int(order[j]),
         'mod': mods[j], **pairs[j]} for j in range(2)
    ]


def _aggregate(records: list[dict]) -> dict:
    output = {'n_pairs': len(records),
              'ser': float(np.mean([r['ser'] for r in records])),
              'ber': float(np.mean([r['ber'] for r in records]))}
    if records and 'baseline_ser' in records[0]:
        baseline_ser = float(np.mean([r['baseline_ser'] for r in records]))
        baseline_ber = float(np.mean([r['baseline_ber'] for r in records]))
        output.update({
            'baseline_ser': baseline_ser,
            'baseline_ber': baseline_ber,
            'ser_gain_vs_mixture_pp': 100 * (baseline_ser - output['ser']),
            'ber_gain_vs_mixture_pp': 100 * (baseline_ber - output['ber']),
        })
    return output


def run_self_test() -> None:
    rng = np.random.default_rng(12345)
    const1 = _get_constellation('QPSK')
    const2 = _get_constellation('8PSK')
    labels1 = rng.integers(0, len(const1), size=256)
    labels2 = rng.integers(0, len(const2), size=256)
    a1 = 0.7 * np.exp(0.4j)
    a2 = 0.5 * np.exp(-0.7j)
    oscillator = np.exp(2j * np.pi * 3.0 * np.arange(256) / 16)
    y = (a1 * const1[labels1] + a2 * oscillator * const2[labels2]
         + 0.001 * (rng.standard_normal(256) + 1j * rng.standard_normal(256)))
    result = fit_em(y, const1, const2, oscillator,
                    n_restarts=48, n_iter=40, seed=123)
    assert result['objective'] < 1e-5
    for j, mod_name in enumerate(('QPSK', '8PSK')):
        score = score_labels(result['labels'][j], (labels1, labels2)[j], mod_name)
        assert score['ser'] == 0.0 and score['ser_differential'] == 0.0
    print('Joint-EM recovery up to constellation symmetry and its '
          'differential-label check passed.', flush=True)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_per_cell', type=int,
                        default=C.DataConfig.test_n_per_cell)
    parser.add_argument('--snr_points', type=float, nargs='+',
                        default=C.SignalConfig.snr_test_points)
    parser.add_argument('--n_restarts', type=int, default=12)
    parser.add_argument('--n_iter', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261225)
    parser.add_argument('--out', default=os.path.join(
        C.RESULTS_DIR, 'review1_joint_em.json'))
    return parser.parse_args()


def main() -> None:
    args = get_args()
    run_self_test()
    # Reproduce the K=2 subset of the full variable-K stream, including the
    # RNG draws for all other K values rather than generating a new K=2 set.
    ds = CommBSSVarKTestDataset(
        n_per_cell=args.n_per_cell, snr_points=args.snr_points,
        mod_types=MOD_TYPES, k_lo=1, k_hi=3, k_extrap=4, k_slots=4,
        signal_length=C.SignalConfig.signal_length,
        sample_rate=C.SignalConfig.sample_rate,
        carrier_base=C.SignalConfig.carrier_base,
        freq_gap_range=C.SignalConfig.freq_gap_range,
        seed=C.DataConfig.test_seed, return_carriers=True)
    ds.samples = [s for s in ds.samples if s['k'] == 2]
    print(f'Joint EM: {len(ds)} fixed-K=2 bursts; '
          f'{args.n_restarts} starts x <= {args.n_iter} iterations', flush=True)
    all_pairs, burst_records = [], []
    for i, sample in enumerate(ds.samples):
        detection = detect_mixture(
            sample['mixture'][0].numpy(), sample['carriers'], sample['mods'],
            args.n_restarts, args.n_iter, args.seed + i)
        pairs = score_detection(sample, detection)
        for pair in pairs:
            pair['snr'] = sample['snr']
            j = pair['source_idx']
            baseline_ser, baseline_ber = ser_comp_one(
                sample['mixture'][0], sample['sources'][j, 0],
                int(sample['mods'][j]), float(sample['carriers'][j]))
            pair['baseline_ser'] = baseline_ser
            pair['baseline_ber'] = baseline_ber
        all_pairs.extend(pairs)
        burst_records.append({
            'index': i, 'snr': sample['snr'], 'pairs': pairs,
            'objective': detection['objective'],
            'iterations': detection['iterations'],
            'coefficient_abs': [abs(v) for v in detection['coefficients']],
        })
        if (i + 1) % 50 == 0 or i + 1 == len(ds):
            current = _aggregate(all_pairs)
            print(f'  {i + 1}/{len(ds)} bursts; SER={current["ser"]:.4f}, '
                  f'BER={current["ber"]:.4f}', flush=True)
    payload = {
        'design': {
            'test_seed': C.DataConfig.test_seed,
            'n_per_cell': args.n_per_cell,
            'snr_points': args.snr_points,
            'k': 2,
            'n_restarts': args.n_restarts,
            'max_iterations': args.n_iter,
            'estimator_seed': args.seed,
            'receiver': ('multi-start alternating least-squares joint-constellation '
                         'detector on matched-filtered mixture'),
            'oracle_side_information': ('two carrier frequencies, modulation types, '
                                        'K=2 and the fixed symbol grid'),
            'reference_symbols_for_estimation': False,
            'pairing': ('PIT-style minimum combined SER for identical modulation '
                        'types; otherwise source identity follows known carriers; '
                        'coherent scores resolve residual constellation symmetry '
                        'only for evaluation, never during detection'),
            'differential_metric': ('PSK adjacent-symbol phase-transition SER/BER; '
                                    'no phase-symmetry disambiguation, and not a '
                                    'differentially encoded transmitter benchmark'),
            'model_scope': ('memoryless per-symbol model with exact known '
                            'inter-carrier rotation; no multipath-ISI model and '
                            'no guarantee of global optimum'),
        },
        'summary': {
            **_aggregate(all_pairs),
            'per_mod': {m: _aggregate([r for r in all_pairs if r['mod'] == m])
                        for m in MOD_TYPES},
            'per_snr': {str(s): _aggregate(
                [r for r in all_pairs if r['snr'] == s])
                for s in args.snr_points},
            'differential_psk': {
                'n_pairs': sum('ser_differential' in r for r in all_pairs),
                'ser': float(np.mean([r['ser_differential'] for r in all_pairs
                                      if 'ser_differential' in r])),
                'ber': float(np.mean([r['ber_differential'] for r in all_pairs
                                      if 'ber_differential' in r])),
            },
        },
        'bursts': burst_records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f"saved {args.out}; SER={payload['summary']['ser']:.4f}; "
          f"BER={payload['summary']['ber']:.4f}", flush=True)


if __name__ == '__main__':
    main()
