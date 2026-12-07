#!/usr/bin/env python3
"""Generate Figure 3: Unanswerable subtype detection & cross-domain probe AUROC transfer."""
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
    'legend.fontsize': 8.0,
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


def main():
    lock = json.loads((REPO_ROOT / 'results/json/self_verify_v1/decision_lock.json').read_text(encoding='utf-8'))
    tm = json.loads((REPO_ROOT / 'results/json/self_verify_v1/target_metrics.json').read_text(encoding='utf-8'))
    diag = json.loads((REPO_ROOT / 'results/json/self_verify_v1/diagnostics.json').read_text(encoding='utf-8'))
    ev = json.loads((REPO_ROOT / 'results/json/historical/research_summary_evidence.json').read_text(encoding='utf-8'))
    ev_by = {c['key']: c for c in ev['conditions']}

    CORAL = '#E76F51'
    TEAL = '#2A9D8F'
    DEEP_TEAL = '#264653'
    GRAY = '#94A3B8'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25), gridspec_kw={'width_ratios': [1.25, 1.0]})
    fig.patch.set_facecolor('white')

    # --- Panel (a): Subtype Detection Breakdown (Post-Hoc Diagnostic) ---
    sub_sv = diag['subtypes_official_posthoc']
    rev = diag['review_categories_posthoc']
    e17_sub = ev_by['recovery/E-17']['subtypes']
    t1_sub = ev_by['recal/T1-17-iqr119-a10']['subtypes']

    cats = [
        'Fictional\n(n=100)',
        'Bad\n(n=52)',
        'Q-Mod\n(n=10)',
        'Missing Text\nU (n=9)',
        'Missing Fig\nM (n=12)',
    ]
    # Note: recovery/E-17 had U+M=3/21 in unknown_validity_ko.md; for official subtypes exact counts from evidence.json
    # Show T1-17 (transductive) vs Ours PRIMARY across all 5 categories + E-17 on official 3
    t1_rates = [
        100 * t1_sub['Fictional']['detected'] / 100,
        100 * t1_sub['Bad']['detected'] / 52,
        100 * t1_sub['Question modified']['detected'] / 10,
        100 * rev['U']['recal_t1_17_detected'] / rev['U']['total'],
        100 * rev['M']['recal_t1_17_detected'] / rev['M']['total'],
    ]
    sv_prim_rates = [
        100 * sub_sv['Fictional']['primary_detected'] / 100,
        100 * sub_sv['Bad']['primary_detected'] / 52,
        100 * sub_sv['Question modified']['primary_detected'] / 10,
        100 * rev['U']['primary_detected'] / rev['U']['total'],
        100 * rev['M']['primary_detected'] / rev['M']['total'],
    ]
    sv_dir_rates = [
        100 * sub_sv['Fictional']['cot_direct_detected'] / 100,
        100 * sub_sv['Bad']['cot_direct_detected'] / 52,
        100 * sub_sv['Question modified']['cot_direct_detected'] / 10,
        100 * rev['U']['cot_direct_detected'] / rev['U']['total'],
        100 * rev['M']['cot_direct_detected'] / rev['M']['total'],
    ]

    x = np.arange(len(cats))
    w = 0.27
    b1 = ax1.bar(x - w, t1_rates, w * 0.92, label='recal/T1-17 (Transductive IQR)', color=GRAY, edgecolor='white', lw=0.6, zorder=3)
    b2 = ax1.bar(x, sv_dir_rates, w * 0.92, label='Ours: COT_DIRECT (1-call)', color=TEAL, edgecolor='white', lw=0.6, zorder=3)
    b3 = ax1.bar(x + w, sv_prim_rates, w * 0.92, label='Ours: PRIMARY (frozen τ*)', color=CORAL, edgecolor='white', lw=0.6, zorder=3)

    for bars in [b1, b2, b3]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=6.6, color='#334155')

    ax1.axvline(2.5, color='#CBD5E1', linestyle='--', linewidth=1.0)
    ax1.text(1.0, 48.0, 'Official MetaMedQA Subtypes', fontsize=7.8, style='italic', color='#475569', ha='center')
    ax1.text(3.5, 67.5, 'Indisputable Missing-Info', fontsize=7.8, style='italic', color='#9A3412', ha='center')

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel('Detection Rate (%)')
    ax1.set_title('(a) Unanswerable Subtype Detection (Post-Hoc)')
    ax1.legend(loc='upper left', fontsize=7.6)

    # --- Panel (b): Zero-Training Single-Item Probe AUROC Transfer ---
    probes = ['bin_q', 'bin_cot', 'bin_avg', 'logit_f']
    probe_lbls = ['bin_q\n(Pre-CoT\nYES/NO)', 'bin_cot\n(Post-CoT\nYES/NO)', 'bin_avg\n(Mean\nPre+Post)', 'logit_f\n(6-Way\nFINAL: F)']
    src_auroc = [lock['auroc_source_select'][k]['overall']['auroc'] for k in probes]
    tgt_auroc = [tm['target_score_diagnostics_auroc'][k]['auroc'] for k in probes]

    x2 = np.arange(len(probes))
    w2 = 0.34
    p1 = ax2.bar(x2 - w2 / 2, src_auroc, w2 * 0.92, label='Source Select (Non-Med, n=538)', color=DEEP_TEAL, edgecolor='white', lw=0.6, zorder=3)
    p2 = ax2.bar(x2 + w2 / 2, tgt_auroc, w2 * 0.92, label='MetaMedQA Target (n=1,373)', color=CORAL, edgecolor='white', lw=0.6, zorder=3)
    ax2.axhline(0.50, color='#64748B', linestyle=':', linewidth=1.2, zorder=2)
    ax2.text(3.46, 0.512, 'Chance (0.50)', fontsize=7.2, color='#475569', ha='right', va='bottom',
             bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.88), zorder=5)

    for bars in [p1, p2]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=7.4, color='#1E293B', fontweight='bold')

    ax2.annotate('6-way logit\ncollapses', xy=(3 + w2 / 2, tgt_auroc[3] - 0.01), xytext=(3 + w2 / 2, 0.305),
                 fontsize=7.4, color='#9A3412', fontweight='bold', ha='center',
                 bbox=dict(boxstyle='round,pad=0.18', fc='#FFF7F5', ec='#F4C4B8', lw=0.7),
                 arrowprops=dict(arrowstyle='->', color='#9A3412', lw=1.0), zorder=6)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(probe_lbls, fontsize=8.0)
    ax2.set_ylim(0.25, 0.92)
    ax2.set_ylabel('AUROC (Gold F vs. Non-F)')
    ax2.set_title('(b) Single-Item Probe Transfer (0-Training)')
    ax2.legend(loc='upper left', fontsize=7.5)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / 'fig_diagnostics.pdf')
    fig.savefig(OUT_DIR / 'fig_diagnostics.png', dpi=300)
    plt.close(fig)
    print('Saved fig_diagnostics.{pdf,png}')


if __name__ == '__main__':
    main()
