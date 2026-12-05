"""Generate Figure 0: Conceptual Architecture Diagram of the 5-Layer BESS Service Organization Simulator."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "paper" / "figures" / "fig0_architecture_pipeline.png"


def draw_box(ax, x, y, w, h, title, lines, fc, ec, title_fc):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2,
    )
    ax.add_patch(box)
    # Header bar
    hdr_h = 0.055
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=title_fc, edgecolor=ec, linewidth=1.2, zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
            color="white", fontweight="bold", fontsize=9.0, zorder=4)
    body = "\n".join(lines)
    ax.text(x + 0.012, y + h - hdr_h - 0.022, body, ha="left", va="top",
            color="#1f2933", fontsize=7.8, linespacing=1.35, zorder=4, parse_math=False)


def draw_arrow(ax, x1, y1, x2, y2, label="", rad=0.0, label_xy=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color="#334e68", linewidth=1.35,
        connectionstyle=f"arc3,rad={rad}", zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx, my = label_xy if label_xy is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.015)
        ax.text(mx, my, label, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color="#334e68",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd2d9", linewidth=0.6, alpha=0.96),
                zorder=6)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        0.5, 0.965,
        "End-to-End Stochastic Discrete-Event Architecture for Utility-Scale BESS Service Organization Modeling",
        ha="center", va="center", fontsize=12.2, fontweight="bold", color="#102a43",
    )

    # Layer 1: Geospatial & Provenance Inputs
    draw_box(
        ax, 0.02, 0.59, 0.28, 0.32,
        "1. Geospatial & Provenance Layer",
        [
            "• EIA Form 860M (Oct 2026): 585 US plants",
            "  (lat/lon, MW, MWh, Entity, BA: ERCOT/CAISO)",
            "• Capacity-weighted k-medoids hub clustering",
            "  + Haversine × 1.22 U.S. road circuity",
            "• BLS OEWS (May 2025) wages + 1.43× ECEC",
            "• IRS ($0.70/mi) & GSA per diem (2025 USD)",
            "• 3-Tier Provenance: Primary / Proxy / Sweep",
        ],
        fc="#f0f6fc", ec="#0072B2", title_fc="#0072B2",
    )

    # Layer 2: Reliability & PM Engine
    draw_box(
        ax, 0.36, 0.59, 0.28, 0.32,
        "2. Reliability & PM Event Engine",
        [
            "• 7 Subsystems: PCS, HVAC, BMS, Modules,",
            "  MV Feeders (IEEE 493), MPT, Site Controller",
            "• Non-homogeneous Weibull wear-out hazard",
            "  × regional thermal climate stress factor",
            "• Remote ROC/SCADA triage filter (p_rem)",
            "• Annual routine PM + 5-yr major PM (incl. HV)",
            "  (decoupled from cell capacity augmentation)",
        ],
        fc="#fef9f0", ec="#E69F00", title_fc="#C98200",
    )

    # Layer 3: Discrete-Event Dispatch & Spares
    draw_box(
        ax, 0.70, 0.59, 0.28, 0.32,
        "3. DES Operations & Spares Engine",
        [
            "• Parts-Ready Queueing & 5-Clock Downtime:",
            "  max(Arrival, Parts) + Wrench (no idle hold)",
            "• Shift-Aware Pools (Field + HV): Mon–Fri",
            "  40 hr/wk reg; 60 hr/wk & 2,496 hr/yr cap",
            "• Priority dispatch: FIFO, MW, LD-Risk-Aware",
            "• Internal Two-Echelon + OEM Spares:",
            "  On-Site → Regional Hub → OEM Stockout",
        ],
        fc="#f0faf5", ec="#009E73", title_fc="#00805d",
    )

    # Layer 4: Contractual Availability & LD Engine
    draw_box(
        ax, 0.04, 0.05, 0.42, 0.33,
        "4. Contractual Availability & Asymmetric LD Engine",
        [
            "• Sweep-line capacity-capped EUH (≤100% cap, cross-yr split):",
            "  A_s,y = 1 - (Forced EUH + PM Overrun) / (8760 - Excused PM)",
            "• Contractual excused PM carve-out cap (168 hrs/yr)",
            "• Dual-Mode LDs (<98% guarantee, constant 2025 USD):",
            "  – Mode A: Merchant Revenue ($/MWh; uncapped or 25% cap)",
            "  – Mode B: OEM LTSA Fee-Multiplier (1.5×, 25% annual cap)",
            "• Tracks Expected LD, P90 Tail LD & <90% Severe Breach risk",
        ],
        fc="#fdf2f0", ec="#D55E00", title_fc="#C04E00",
    )

    # Layer 5: 15-Year Financial Rollup & Sensitivity
    draw_box(
        ax, 0.54, 0.05, 0.44, 0.33,
        "5. 15-Yr Financial Rollup & Global Sensitivity",
        [
            "• Real 2025 USD escalators: Labor (g_L), Parts (g_P), 1.5× FLSA OT",
            "• Discounted 15-yr NPV $/kWh, $/kW-yr & CAPEX Share (%)",
            "• Benchmarks: PNNL ($5.45/kW-yr) & NREL ATB ($43.71/kW-yr)",
            "• Monte Carlo (P10/P50/P90) + paired CRN 95% CIs",
            "• Sweeps: Staffing Cliff, Spares ROI, Regional Hub Count",
            "• Converged 2nd-Order SALib Sobol (S1, ST, S2) & OAT Tornado",
        ],
        fc="#f7f2fa", ec="#7A3E9D", title_fc="#6B318E",
    )

    # Connecting arrows (cleanly routed through middle corridor with zero overlap)
    draw_arrow(ax, 0.312, 0.75, 0.348, 0.75, "Site & Hub\nTopology", label_xy=(0.33, 0.81))
    draw_arrow(ax, 0.652, 0.75, 0.688, 0.75, "Fault & PM\nStreams", label_xy=(0.67, 0.81))
    # Layer 3 -> Layer 4 (right-hand arc downward)
    draw_arrow(ax, 0.84, 0.578, 0.34, 0.392, "5-Clock EUH,\nLabor & Parts", rad=-0.08, label_xy=(0.66, 0.455))
    # Feedback loop Layer 4 -> Layer 3 (left-hand arc upward)
    draw_arrow(ax, 0.25, 0.392, 0.73, 0.578, "YTD Availability Margin\n(LD-Risk-Aware Priority Feedback)", rad=-0.09, label_xy=(0.36, 0.515))
    # Layer 4 -> Layer 5
    draw_arrow(ax, 0.472, 0.215, 0.528, 0.215, "Annual LDs\n& Availability", label_xy=(0.50, 0.275))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated: {OUT}")


if __name__ == "__main__":
    main()
