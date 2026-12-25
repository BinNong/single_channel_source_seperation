"""Plot the modulation-aware joint-EM baseline against learned routes."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESTINATIONS = [os.path.join(HERE, 'figures'),
                os.path.normpath(os.path.join(HERE, '..', 'paper5', 'figures'))]
MODULATIONS = ['BPSK', 'QPSK', '8PSK', '16QAM']


def main() -> None:
    with open(os.path.join(HERE, 'results', 'review1_joint_em.json')) as fh:
        joint = json.load(fh)['summary']
    with open(os.path.join(HERE, 'results', 's3', 'summary_s3.json')) as fh:
        s3 = json.load(fh)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax = axes[0]
    snrs = sorted(int(s) for s in joint['per_snr'])
    ax.plot(snrs, [joint['per_snr'][str(s)]['ser'] for s in snrs], 'o-',
            label='Joint-EM SER', color='#1f77b4')
    ax.plot(snrs, [joint['per_snr'][str(s)]['baseline_ser'] for s in snrs], 's-',
            label='Mixture SER', color='#7f7f7f')
    for config, color, label in (
            ('mse', '#2ca02c', 'MSE separate (pooled)'),
            ('ser', '#d62728', 'Soft-SER separate (pooled)')):
        value = float(np.mean(s3['s2_routes_k2'][config]['ser']))
        ax.axhline(value, color=color, linestyle='--', label=label)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('SER')
    ax.set_title('(a) Joint detection improves with SNR')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(len(MODULATIONS))
    width = 0.19
    series = [
        ('ser', 'Joint SER', '#1f77b4', -1.5),
        ('ber', 'Joint BER', '#6baed6', -0.5),
        ('baseline_ser', 'Mixture SER', '#7f7f7f', 0.5),
        ('baseline_ber', 'Mixture BER', '#c7c7c7', 1.5),
    ]
    for key, label, color, offset in series:
        values = [joint['per_mod'][m][key] for m in MODULATIONS]
        ax.bar(x + offset * width, values, width=width, label=label,
               color=color, edgecolor='black', linewidth=0.3)
    ax.set_xticks(x, MODULATIONS)
    ax.set_ylabel('Error rate')
    ax.set_title('(b) Benefit is modulation-dependent')
    ax.grid(alpha=0.25, axis='y')
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(w_pad=2.0)
    for destination in DESTINATIONS:
        os.makedirs(destination, exist_ok=True)
        for extension in ('pdf', 'png'):
            path = os.path.join(destination, f'joint_em.{extension}')
            fig.savefig(path, dpi=220, bbox_inches='tight')
            print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
