"""Regenerate Paper 5's oracle-counterfactual figure from its JSON result."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(HERE, 'results', 'oracle_counterfactual.json')
DESTINATIONS = [
    os.path.join(HERE, 'figures'),
    os.path.normpath(os.path.join(HERE, '..', 'paper5', 'figures')),
]
ATTENUATIONS = ['0', '3', '6', '10', '15', '20']
COLORS = {'BPSK': '#1f77b4', 'QPSK': '#2ca02c',
          '8PSK': '#d62728', '16QAM': '#9467bd'}
MARKERS = {'BPSK': 'o', 'QPSK': 's', '8PSK': '^', '16QAM': 'D'}


def main():
    with open(RESULT) as fh:
        data = json.load(fh)
    results = data['results']
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25))

    ax = axes[0]
    x = np.arange(len(ATTENUATIONS))
    for arm, color, label in (
            ('all_residual', '#1f77b4', 'all residual'),
            ('interference_only', '#d62728', 'interference only')):
        ser = [results[f'{arm}__{a}']['ser'] for a in ATTENUATIONS]
        ber = [results[f'{arm}__{a}']['ber'] for a in ATTENUATIONS]
        ax.plot(x, ser, color=color, marker='o', label=f'SER: {label}')
        ax.plot(x, ber, color=color, marker='s', linestyle='--',
                label=f'BER: {label}')
    clean = results['all_residual__inf']
    no_interference = results['interference_only__inf']
    x_perfect = 5.65
    for result, color in ((clean, '#1f77b4'),
                          (no_interference, '#d62728')):
        ax.scatter([x_perfect], [result['ser']], color=color, marker='o',
                   clip_on=False)
        ax.scatter([x_perfect], [result['ber']], color=color, marker='s',
                   clip_on=False)
    ax.set_xticks(list(x) + [x_perfect],
                  [f'{a} dB' for a in ATTENUATIONS] + ['$\\infty$'])
    ax.set_xlim(-0.3, 6.05)
    ax.set_xlabel('Oracle residual attenuation')
    ax.set_ylabel('Compensated error rate')
    ax.set_ylim(-0.01, 0.54)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('(a) Bit errors respond when residuals are actually removed')

    ax = axes[1]
    reference = data['awgn_reference']
    gamma = np.asarray(reference['gamma_db'])
    for mod in ('BPSK', 'QPSK', '8PSK', '16QAM'):
        theory = np.maximum(reference['ser_by_mod'][mod], 1e-6)
        ax.plot(gamma, theory, color=COLORS[mod], alpha=0.65,
                label=f'{mod}: AWGN')
        measured_x, measured_y = [], []
        for attenuation in ATTENUATIONS:
            r = results[f'all_residual__{attenuation}']['per_mod'][mod]
            if r['symbol_sinr_db'] is not None and r['ser'] > 0:
                measured_x.append(r['symbol_sinr_db'])
                measured_y.append(r['ser'])
        ax.plot(measured_x, measured_y, color=COLORS[mod],
                marker=MARKERS[mod], linestyle='none', markersize=6,
                markeredgecolor='black', markeredgewidth=0.35,
                label=f'{mod}: oracle measured')
    ax.set_yscale('log')
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlim(-5, 25)
    ax.set_xlabel('Post-matched-filter symbol-grid SINR (dB)')
    ax.set_ylabel('SER (log scale)')
    ax.grid(alpha=0.25, which='both')
    ax.legend(fontsize=6.8, ncol=2, loc='lower left')
    ax.set_title('(b) AWGN reference and measured oracle response')

    fig.tight_layout(w_pad=2.0)
    for destination in DESTINATIONS:
        os.makedirs(destination, exist_ok=True)
        for extension in ('pdf', 'png'):
            path = os.path.join(destination, f'oracle_counterfactual.{extension}')
            fig.savefig(path, dpi=220, bbox_inches='tight')
            print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
