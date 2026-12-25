"""Plot per-modulation oracle SER/BER against symbol-grid SINR."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESTINATIONS = [os.path.join(HERE, 'figures'),
                os.path.normpath(os.path.join(HERE, '..', 'paper5', 'figures'))]
ATTENUATIONS = ['0', '3', '6', '10', '15', '20']
MODULATIONS = ['BPSK', 'QPSK', '8PSK', '16QAM']
COLORS = {'BPSK': '#1f77b4', 'QPSK': '#2ca02c',
          '8PSK': '#d62728', '16QAM': '#9467bd'}


def main() -> None:
    with open(os.path.join(HERE, 'results', 'oracle_counterfactual.json')) as fh:
        payload = json.load(fh)
    results, reference = payload['results'], payload['awgn_reference']
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.6), sharey=True)
    for ax, mod in zip(axes.flat, MODULATIONS):
        x, ser, ber = [], [], []
        for attenuation in ATTENUATIONS:
            row = results[f'all_residual__{attenuation}']['per_mod'][mod]
            if row['symbol_sinr_db'] is not None and row['ser'] > 0:
                x.append(row['symbol_sinr_db'])
                ser.append(row['ser'])
                ber.append(row['ber'])
        color = COLORS[mod]
        ax.plot(x, ser, 'o-', color=color, label='Measured SER')
        ax.plot(x, ber, 's--', color=color, label='Measured BER')
        ax.plot(reference['gamma_db'],
                np.maximum(reference['ser_by_mod'][mod], 1e-6),
                ':', color='black', linewidth=1.2, label='AWGN SER reference')
        ax.set_yscale('log')
        ax.set_ylim(1e-5, 1.0)
        ax.set_title(mod)
        ax.set_xlabel('Mean symbol-grid SINR (dB)')
        ax.grid(alpha=0.25, which='both')
        if mod in ('BPSK', '8PSK'):
            ax.set_ylabel('Error rate (log scale)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle('All-residual oracle attenuation by modulation; '
                 'per-group mean SINR and error rates', y=0.995)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97), h_pad=2.0)
    for destination in DESTINATIONS:
        os.makedirs(destination, exist_ok=True)
        for extension in ('pdf', 'png'):
            path = os.path.join(destination, f'oracle_modulation.{extension}')
            fig.savefig(path, dpi=220, bbox_inches='tight')
            print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
