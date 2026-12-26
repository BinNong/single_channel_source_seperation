"""Regenerate the R2.4 figure from the original grid and ten-seed controls."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(HERE, 'results', 'r24_summary.json')
DESTINATIONS = [
    os.path.join(HERE, 'figures'),
    os.path.normpath(os.path.join(HERE, '..', 'paper5', 'figures')),
]
TEMP_CONFIGS = ['ser_s0.05', 'ser_s0.1', 'ser_s0.2', 'ser_s0.5', 'ser_s1.0']


def main():
    with open(RESULT) as fh:
        data = json.load(fh)
    summary = data['summary']
    if any(summary[c]['n_seeds'] != 5 for c in (*TEMP_CONFIGS, 'ber_s0.1')):
        raise ValueError('R2.4 figure requires complete original five-seed results')
    with open(os.path.join(HERE, 'results', 'review1_10seed_summary.json')) as fh:
        expanded = json.load(fh)
    assert not expanded['design']['partial_output']
    for target, source in (('ser_s0.1', 'ser'), ('ser_s0.5', 'ser_s0.5'),
                           ('ber_s0.1', 'ber_s0.1')):
        r, e = summary[target], expanded['summary'][source]
        assert e['n_seeds'] == 10 and not e['missing_seeds']
        r['n_seeds'] = 10
        r['si_sdri'] = e['si_sdri_db']
        r['ser'] = e['overall']['ser_matched']
        r['ber'] = e['overall']['ber_matched']
        r['count_acc'] = e['count_acc']
        r['per_k'] = {str(k): {
            'ser': e['per_k'][str(k)]['ser_matched'],
            'ber': e['per_k'][str(k)]['ber_matched'],
        } for k in (1, 2, 3)}

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    x = np.array([summary[c]['sigma2'] for c in TEMP_CONFIGS])
    for metric, color, marker in (('ser', '#1f77b4', 'o'),
                                  ('ber', '#d62728', 's')):
        mean = np.array([summary[c][metric]['mean'] for c in TEMP_CONFIGS])
        std = np.array([summary[c][metric]['std'] for c in TEMP_CONFIGS])
        ax.errorbar(x, mean, yerr=std, color=color, marker=marker,
                    capsize=3, label=metric.upper())
    ax.set_xscale('log')
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_xlabel(r'Soft-decision Gaussian width $\sigma^2$ (log scale)')
    ax.set_ylabel('Compensated error rate')
    ax.grid(alpha=0.25, which='both')
    ax.legend()
    ax.set_title('(a) Soft-SER temperature response (5/10 seeds)')

    ax = axes[1]
    labels = ['Pooled', 'K=1', 'K=2', 'K=3']
    per_ser, per_ber = [], []
    for c in ('ser_s0.1', 'ber_s0.1'):
        per_ser.append([summary[c]['ser']['mean']]
                       + [summary[c]['per_k'][str(k)]['ser']['mean']
                          for k in (1, 2, 3)])
        per_ber.append([summary[c]['ber']['mean']]
                       + [summary[c]['per_k'][str(k)]['ber']['mean']
                          for k in (1, 2, 3)])
    width = 0.2
    pos = np.arange(len(labels))
    series = [
        ('soft-SER loss: SER', per_ser[0], '#1f77b4', -1.5, ''),
        ('Gray-bit loss: SER', per_ser[1], '#1f77b4', -0.5, '//'),
        ('soft-SER loss: BER', per_ber[0], '#d62728', 0.5, ''),
        ('Gray-bit loss: BER', per_ber[1], '#d62728', 1.5, '//'),
    ]
    for label, values, color, offset, hatch in series:
        ax.bar(pos + offset * width, values, width=width, color=color,
               alpha=0.75, hatch=hatch, edgecolor='black', linewidth=0.35,
               label=label)
    ax.set_xticks(pos, labels)
    ax.set_ylabel('Compensated error rate')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title('(b) Symbol CE vs. Gray-bit CE, $\\sigma^2=0.1$')

    fig.tight_layout(w_pad=2.0)
    for destination in DESTINATIONS:
        os.makedirs(destination, exist_ok=True)
        for extension in ('pdf', 'png'):
            path = os.path.join(destination, f'r24_bit_temperature.{extension}')
            fig.savefig(path, dpi=220, bbox_inches='tight')
            print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
