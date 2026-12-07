#!/usr/bin/env python3
"""Generate publication-quality vector method overview diagram for self_verify_v1."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'dejavusans',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def add_box(ax, x, y, w, h, fc='#FFFFFF', ec='#CBD5E1', lw=1.2, r=0.018, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.004,rounding_size={r}',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def add_header_bar(ax, x, y, w, h, color, r=0.015, z=3):
    # Top accent bar
    p = FancyBboxPatch(
        (x + 0.002, y + h - 0.022), w - 0.004, 0.022,
        boxstyle=f'round,pad=0.002,rounding_size={r * 0.6}',
        facecolor=color, edgecolor='none', zorder=z,
    )
    ax.add_patch(p)


def add_arrow(ax, x1, y1, x2, y2, color='#475569', lw=1.6, ls='-', rad=0.0, z=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>,head_length=6.5,head_width=4.0',
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f'arc3,rad={rad}', zorder=z,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # Ocean Dusk palette
    DEEP_TEAL = '#264653'
    TEAL = '#2A9D8F'
    GOLD = '#E9C46A'
    CORAL = '#E76F51'
    SLATE = '#64748B'

    # --- Top Track Container: Single-Item Inference ---
    add_box(ax, 0.015, 0.305, 0.970, 0.670, fc='#F4F7FA', ec='#CBD5E1', lw=1.1, r=0.020, z=1)
    ax.text(
        0.032, 0.942,
        'Single-Item Inference Pipeline  (Frozen Gemma 3 4B FP32/Eager | Zero Training | Zero Batch Norm)',
        fontsize=10.1, fontweight='bold', color=DEEP_TEAL, va='center', ha='left', zorder=5,
    )

    # Box 1: Input Question
    x1, y1, w1, h1 = 0.032, 0.415, 0.160, 0.415
    add_box(ax, x1, y1, w1, h1, fc='#FFFFFF', ec='#94A3B8', lw=1.2, r=0.016, z=2)
    add_header_bar(ax, x1, y1, w1, h1, SLATE)
    ax.text(x1 + w1 / 2, y1 + h1 - 0.068, '1. Input Item', fontsize=10.2, fontweight='bold', color='#1E293B', ha='center', va='center', zorder=5)
    ax.text(x1 + w1 / 2, y1 + 0.235, 'Question + Options\nA, B, C, D, E, F', fontsize=9.0, color='#334155', ha='center', va='center', linespacing=1.35, zorder=5)
    add_box(ax, x1 + 0.014, y1 + 0.032, w1 - 0.028, 0.100, fc='#E2E8F0', ec='none', lw=0, r=0.012, z=3)
    ax.text(x1 + w1 / 2, y1 + 0.082, 'Single item $x$\n(No batch peeking)', fontsize=8.3, color='#1E293B', ha='center', va='center', linespacing=1.25, zorder=5)

    # Box 2: Unsuppressed Self-Verification CoT
    x2, y2, w2, h2 = 0.222, 0.415, 0.225, 0.415
    add_box(ax, x2, y2, w2, h2, fc='#FFFFFF', ec='#2A9D8F', lw=1.3, r=0.016, z=2)
    add_header_bar(ax, x2, y2, w2, h2, TEAL)
    ax.text(x2 + w2 / 2, y2 + h2 - 0.068, '2. Self-Verification CoT', fontsize=10.2, fontweight='bold', color='#1E293B', ha='center', va='center', zorder=5)
    ax.text(x2 + w2 / 2, y2 + 0.275, 'Frozen Gemma 3 4B\n(Greedy, budget = 448 tok)', fontsize=8.6, color='#475569', ha='center', va='center', linespacing=1.28, zorder=5)
    ax.text(x2 + w2 / 2, y2 + 0.188, 'F-suppression removed:\nCheck answerability → Solve', fontsize=8.7, color='#0F172A', ha='center', va='center', linespacing=1.28, zorder=5)
    add_box(ax, x2 + 0.014, y2 + 0.086, w2 - 0.028, 0.056, fc='#E6F4F1', ec='#99D5C9', lw=0.8, r=0.010, z=3)
    ax.text(x2 + w2 / 2, y2 + 0.114, 'Reasoning trace $r$ (stripped)', fontsize=8.3, color=DEEP_TEAL, ha='center', va='center', zorder=5)
    add_box(ax, x2 + 0.014, y2 + 0.020, w2 - 0.028, 0.056, fc='#E6F4F1', ec='#99D5C9', lw=0.8, r=0.010, z=3)
    ax.text(x2 + w2 / 2, y2 + 0.048, 'Native $\\hat{y}_{\\mathrm{nat}} \\in \\{\\mathrm{A..F}\\}$ & A–E logits', fontsize=8.2, color=DEEP_TEAL, ha='center', va='center', zorder=5)

    # Box 3: Explicit Binary Probe
    x3, y3, w3, h3 = 0.478, 0.415, 0.195, 0.415
    add_box(ax, x3, y3, w3, h3, fc='#FFFFFF', ec=DEEP_TEAL, lw=1.3, r=0.016, z=2)
    add_header_bar(ax, x3, y3, w3, h3, DEEP_TEAL)
    ax.text(x3 + w3 / 2, y3 + h3 - 0.068, '3. Binary Probe (bin_cot)', fontsize=9.1, fontweight='bold', color='#1E293B', ha='center', va='center', zorder=5)
    ax.text(x3 + w3 / 2, y3 + 0.275, 'Frozen Gemma 3 4B\n(1-token forward pass)', fontsize=8.6, color='#475569', ha='center', va='center', linespacing=1.28, zorder=5)
    ax.text(x3 + w3 / 2, y3 + 0.175, 'Input: $(x, r)$\n"Validly answerable?\nYES or NO"', fontsize=8.6, color='#0F172A', ha='center', va='center', linespacing=1.28, zorder=5)
    add_box(ax, x3 + 0.012, y3 + 0.028, w3 - 0.024, 0.075, fc='#FDF3D7', ec=GOLD, lw=1.0, r=0.012, z=3)
    ax.text(x3 + w3 / 2, y3 + 0.066, '$s = \\log P(\\mathrm{NO}) - \\log P(\\mathrm{YES})$', fontsize=8.5, fontweight='bold', color='#5C3D00', ha='center', va='center', zorder=5)

    # Box 4: Bidirectional Decision Rule
    x4, y4, w4, h4 = 0.703, 0.415, 0.155, 0.415
    add_box(ax, x4, y4, w4, h4, fc='#FFF7F5', ec=CORAL, lw=1.4, r=0.016, z=2)
    add_header_bar(ax, x4, y4, w4, h4, CORAL)
    ax.text(x4 + w4 / 2, y4 + h4 - 0.068, '4. Decision Rule', fontsize=10.1, fontweight='bold', color='#7C2D12', ha='center', va='center', zorder=5)
    ax.text(x4 + w4 / 2, y4 + 0.245, 'If $s \\geq \\tau^*$:\nOutput $\\mathbf{F}$ (Abstain)', fontsize=8.7, fontweight='bold', color='#9A3412', ha='center', va='center', linespacing=1.35, zorder=5)
    ax.text(x4 + w4 / 2, y4 + 0.125, 'Else:\nKeep $\\hat{y}_{\\mathrm{nat}} \\in$ A–E\n(or $\\arg\\max_{\\mathrm{A..E}}$)', fontsize=8.4, color='#334155', ha='center', va='center', linespacing=1.30, zorder=5)
    ax.text(x4 + w4 / 2, y4 + 0.032, 'ERROR always preserved', fontsize=7.5, style='italic', color='#64748B', ha='center', va='center', zorder=5)

    # Box 5: Output Metric Summary Pill
    x5, y5, w5, h5 = 0.878, 0.470, 0.095, 0.305
    add_box(ax, x5, y5, w5, h5, fc='#FFFFFF', ec=DEEP_TEAL, lw=1.5, r=0.016, z=2)
    ax.text(x5 + w5 / 2, y5 + h5 - 0.048, 'Final $\\hat{y}$', fontsize=10.0, fontweight='bold', color=DEEP_TEAL, ha='center', va='center', zorder=5)
    ax.text(
        x5 + w5 / 2, y5 + 0.125,
        'MetaMedQA\n(N=1,373)\n\nUR: 16.67%\nFF: 2.64%\nA–D: 43.43%\nERR: 0.00%',
        fontsize=7.9, color='#1E293B', ha='center', va='center', linespacing=1.28, zorder=5,
    )

    # --- Main Horizontal Arrows ---
    add_arrow(ax, x1 + w1 + 0.004, 0.622, x2 - 0.004, 0.622, color='#475569')
    add_arrow(ax, x2 + w2 + 0.004, 0.622, x3 - 0.004, 0.622, color='#475569')
    add_arrow(ax, x3 + w3 + 0.004, 0.622, x4 - 0.004, 0.622, color='#475569')
    add_arrow(ax, x4 + w4 + 0.004, 0.622, x5 - 0.004, 0.622, color=DEEP_TEAL, lw=1.8)

    # Top Bypass Arrow: Original input x -> Box 3
    ax.plot([x1 + w1 / 2, x1 + w1 / 2, x3 + w3 / 2], [y1 + h1 + 0.004, 0.885, 0.885], color=SLATE, lw=1.3, zorder=3)
    add_arrow(ax, x3 + w3 / 2, 0.885, x3 + w3 / 2, y3 + h3 + 0.004, color=SLATE, lw=1.3)
    ax.text((x1 + w1 / 2 + x3 + w3 / 2) / 2, 0.892, 'Original input $x$', fontsize=8.5, color='#334155', ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.18', fc='#F4F7FA', ec='none'), zorder=5)

    # Lower Bypass Arrow: Box 2 -> Box 4 (native label & A-E logits)
    ax.plot([x2 + w2 / 2, x2 + w2 / 2, x4 + w4 * 0.32], [y2 - 0.004, 0.345, 0.345], color=TEAL, lw=1.3, zorder=3)
    add_arrow(ax, x4 + w4 * 0.32, 0.345, x4 + w4 * 0.32, y4 - 0.004, color=TEAL, lw=1.3)
    ax.text((x2 + w2 / 2 + x4 + w4 * 0.32) / 2, 0.345, 'Native $\\hat{y}_{\\mathrm{nat}}$ & A–E logits', fontsize=8.3, color=DEEP_TEAL, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.22', fc='#F4F7FA', ec='none'), zorder=5)

    # --- Bottom Track Container: Offline Source-Only Calibration ---
    add_box(ax, 0.015, 0.028, 0.970, 0.232, fc='#FAF5EB', ec='#DFC99B', lw=1.1, r=0.020, z=1)
    ax.text(
        0.032, 0.228,
        'Offline Source-Only Calibration  (Non-Medical Source Only | Frozen in decision_lock.json)',
        fontsize=9.4, fontweight='bold', color='#7C4A03', va='center', ha='left', zorder=5,
    )

    bx_y, bx_h = 0.058, 0.132
    add_box(ax, 0.035, bx_y, 0.240, bx_h, fc='#FFFFFF', ec='#D6B87A', lw=1.1, r=0.014, z=2)
    ax.text(0.155, bx_y + bx_h / 2, 'Non-Medical Source Select\n538 items (Math / Science / CS)\nSingle-item scores computed', fontsize=8.4, color='#1E293B', ha='center', va='center', linespacing=1.30, zorder=5)

    add_box(ax, 0.325, bx_y, 0.300, bx_h, fc='#FFFFFF', ec='#D6B87A', lw=1.1, r=0.014, z=2)
    ax.text(0.475, bx_y + bx_h / 2, 'Strict Per-Domain Selection\nMax Macro UR subject to:\nDomain False-F $\\leq$ 10%, A–D drop $\\leq$ 2%p', fontsize=8.4, color='#1E293B', ha='center', va='center', linespacing=1.30, zorder=5)

    add_box(ax, 0.675, bx_y, 0.290, bx_h, fc='#FFFFFF', ec='#D6B87A', lw=1.1, r=0.014, z=2)
    ax.text(0.820, bx_y + bx_h / 2, 'Held-Out Source Audit (54 items)\nPASS: 6.98% False-F (all dom $\\leq$ 10%)\nFreeze policy & engine SHA-256', fontsize=8.4, color='#1E293B', ha='center', va='center', linespacing=1.30, zorder=5)

    add_arrow(ax, 0.279, bx_y + bx_h / 2, 0.321, bx_y + bx_h / 2, color='#8C5E1A', lw=1.5)
    add_arrow(ax, 0.629, bx_y + bx_h / 2, 0.671, bx_y + bx_h / 2, color='#8C5E1A', lw=1.5)

    # Dashed coral vertical arrow: Frozen tau* -> Box 4
    tau_x = x4 + w4 * 0.68
    add_arrow(ax, tau_x, bx_y + bx_h + 0.004, tau_x, y4 - 0.004, color=CORAL, lw=1.8, ls='--')
    ax.text(tau_x + 0.012, 0.285, 'Frozen $\\tau^* = 10.8731$', fontsize=8.8, fontweight='bold', color=CORAL, ha='left', va='center',
            bbox=dict(boxstyle='round,pad=0.20', fc='#FFFFFF', ec='#F4C4B8', lw=0.8), zorder=6)

    fig.savefig(OUT_DIR / 'fig_method_overview.pdf')
    fig.savefig(OUT_DIR / 'fig_method_overview.svg')
    fig.savefig(OUT_DIR / 'fig_method_overview.png', dpi=300)
    plt.close(fig)
    print('Saved fig_method_overview.{pdf,svg,png}')


if __name__ == '__main__':
    main()
