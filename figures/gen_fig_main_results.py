#!/usr/bin/env python3
"""Generate Figure 2: MetaMedQA main comparison (Pareto frontier + multi-metric bars)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parent

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman'],
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'legend.fontsize': 8.2,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#E2E8F0',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.18,
    'grid.linestyle': '--',
})


def load_main_csv():
    path = REPO_ROOT / 'results/csv/metamedqa_main_comparison.csv'
    with path.open('r', encoding='utf-8') as f:
        return {r['condition_key']: r for r in csv.DictReader(f)}


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return 100.0 * max(0.0, ctr - rad), 100.0 * min(1.0, ctr + rad)


def main():
    data = load_main_csv()
    CORAL = '#E76F51'
    TEAL = '#2A9D8F'
    DEEP_TEAL = '#264653'
    GOLD = '#E9C46A'
    SANDY = '#F4A261'
    GRAY = '#7B8794'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={'width_ratios': [1.05, 1.25]})
    fig.patch.set_facecolor('white')

    # --- Panel (a): Pareto Scatter (False-F vs UNKNOWN Recall) ---
    ax1.axvline(10.0, color='#CBD5E1', linestyle=':', linewidth=1.2, zorder=1)
    ax1.text(9.85, 28.0, '10% False-F cap', fontsize=7.6, color='#64748B', ha='right', va='top')

    # Plot transductive recal seeds connected to show instability
    recal_keys = ['recal/T1-17-iqr119-a10', 'recal/T1-29-iqr119-a10', 'recal/T1-43-iqr119-a10']
    rx = [float(data[k]['false_f_pct']) for k in recal_keys]
    ry = [float(data[k]['unknown_recall_pct']) for k in recal_keys]
    ax1.plot(rx, ry, color='#94A3B8', linestyle='--', linewidth=1.1, zorder=2)
    ax1.scatter(rx, ry, marker='s', s=52, facecolor='#E2E8F0', edgecolor='#64748B', linewidth=1.1, zorder=3,
                label='Transductive cohort IQR (T1 seeds 17/29/43)')
    ax1.annotate('T1-seed17\n(audit fail)', (rx[0], ry[0]), xytext=(rx[0] + 0.15, ry[0] - 3.3),
                 fontsize=7.5, color='#475569', ha='center')
    ax1.annotate('T1-seed43', (rx[2], ry[2]), xytext=(rx[2] + 0.25, ry[2] + 1.5), fontsize=7.4, color='#64748B', ha='center')
    ax1.annotate('T1-seed29', (rx[1], ry[1]), xytext=(rx[1] - 0.1, ry[1] - 2.3), fontsize=7.4, color='#64748B', ha='center')

    # Single-item prior baselines
    single_pts = [
        ('initial/A', 'A (baseline)', (0.55, 2.3), 'o'),
        ('initial/C', 'B / C / D (0%)', (0.65, -0.35), 'o'),
        ('gemma_ar/calibrated-17', 'Gemma-AR', (3.15, 1.85), 'o'),
        ('jev/F4-17', 'JEV F4-17', (2.65, 4.05), '^'),
        ('recovery/E-17', 'Recovery E-17\n(linear head G)', (4.45, 7.25), 'D'),
    ]
    for idx, (k, lbl, (tx, ty), mk) in enumerate(single_pts):
        x = float(data[k]['false_f_pct'])
        y = float(data[k]['unknown_recall_pct'])
        ax1.scatter([x], [y], marker=mk, s=54, color=DEEP_TEAL if k == 'recovery/E-17' else GRAY,
                    edgecolor='white', linewidth=0.8, zorder=4,
                    label='Prior single-item baselines' if idx == 0 else None)
        ax1.text(tx, ty, lbl, fontsize=7.6, color='#334155', va='center')

    # Our Stage 1 methods
    for k, lbl, col, mk, sz, (dx, dy) in [
        ('self_verify_v1/COT_DIRECT', 'Ours: COT_DIRECT\n(15.4%, 1-call)', TEAL, 'D', 78, (0.55, -2.5)),
        ('self_verify_v1/PRIMARY', 'Ours: PRIMARY\n(16.7%, frozen τ*)', CORAL, '*', 190, (0.55, 2.0)),
    ]:
        x = float(data[k]['false_f_pct'])
        y = float(data[k]['unknown_recall_pct'])
        lo, hi = wilson_ci(int(data[k]['unknown_tp']), 162)
        ax1.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt='none', ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75, zorder=5)
        ax1.scatter([x], [y], marker=mk, s=sz, color=col, edgecolor='white', linewidth=0.9, zorder=6,
                    label='Ours: self_verify_v1 (single-item, 0-train)' if k.endswith('PRIMARY') else None)
        ax1.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.0, fontweight='bold', color=col,
                     arrowprops=dict(arrowstyle='-', color=col, lw=0.8, alpha=0.6))

    ax1.set_xlim(-0.4, 10.3)
    ax1.set_ylim(-1.8, 29.5)
    ax1.set_xlabel('False-F Rate on Answerable Items (%)  ↓ better')
    ax1.set_ylabel('UNKNOWN Recall on Gold F (%)  ↑ better')
    ax1.set_title('(a) MetaMedQA Recall–False-F Trade-Off (N = 1,373)')
    ax1.legend(loc='upper left', fontsize=7.4, frameon=True)

    # --- Panel (b): Multi-Metric Grouped Bars (Single-Item Methods) ---
    methods = [
        ('initial/A', 'Init A\n(Base)'),
        ('input_planning_v1/D', 'InputPlan\nD'),
        ('jev/F4-17', 'JEV\nF4-17'),
        ('recovery/E-17', 'Recovery\nE-17'),
        ('self_verify_v1/COT_DIRECT', 'Ours\nDirect'),
        ('self_verify_v1/PRIMARY', 'Ours\nPRIMARY'),
    ]
    x = np.arange(len(methods))
    w = 0.255

    ur_vals, ad_vals, fp_vals = [], [], []
    for k, _ in methods:
        r = data[k]
        ur_vals.append(float(r['unknown_recall_pct']))
        ad_vals.append(float(r['ad_accuracy_pct']))
        fp_vals.append(float(r['f_precision_pct']) if r['f_precision_pct'] != '' else 0.0)

    b1 = ax2.bar(x - w, ur_vals, w * 0.92, label='UNKNOWN Recall (%)', color=CORAL, edgecolor='white', lw=0.6, zorder=3)
    b2 = ax2.bar(x, ad_vals, w * 0.92, label='A–D Accuracy (%)', color=DEEP_TEAL, edgecolor='white', lw=0.6, zorder=3)
    b3 = ax2.bar(x + w, fp_vals, w * 0.92, label='F Precision (%)', color=TEAL, edgecolor='white', lw=0.6, zorder=3)

    for bars, is_fp in [(b1, False), (b2, False), (b3, True)]:
        for idx, bar in enumerate(bars):
            val = bar.get_height()
            if is_fp and methods[idx][0] == 'input_planning_v1/D':
                ax2.text(bar.get_x() + bar.get_width() / 2, 1.0, 'N/A', ha='center', va='bottom', fontsize=6.5, color='#94A3B8')
            else:
                ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.9, f'{val:.1f}', ha='center', va='bottom', fontsize=6.8, color='#334155',
                         fontweight='bold' if idx >= 4 else 'normal')

    # Subtle highlight box around our two columns
    ax2.axvspan(3.55, 5.48, color='#FDF1ED', alpha=0.55, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in methods], fontsize=8.3)
    ax2.set_ylim(0, 58)
    ax2.set_ylabel('Percentage (%)')
    ax2.set_title('(b) Single-Item Performance Across Primary & Safety Metrics')
    ax2.legend(loc='upper left', ncol=3, fontsize=7.6)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / 'fig_main_results.pdf')
    fig.savefig(OUT_DIR / 'fig_main_results.png', dpi=300)
    plt.close(fig)
    print('Saved fig_main_results.{pdf,png}')


if __name__ == '__main__':
    main()
