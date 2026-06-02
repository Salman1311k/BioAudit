# ==============================================================================
# MedVerify AI v0.5 — Chart Builder Functions
# Module: ui/charts.py
#
# All Plotly chart / figure builders extracted from app.py.
# Imported by app.py at startup:
#
#   from ui.charts import (
#       build_plotly_dag,
#       build_evaluation_scorecard_chart,
#       build_attrition_funnel_chart,
#       build_csrm_heatmap,
#       build_model_reliability_scorecard,
#       build_accreditation_curve_chart,
#       _node_tier,
#   )
# ==============================================================================

import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from causal_engine import PALETTE_ENGINE, ACCREDITATION_TIERS, LEADERBOARD_ARCHETYPES


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _node_tier(node_name: str) -> str:
    """
    Returns a visual tier label for a DAG node based on its name convention.

      _mut suffix  → 'mutation'   (upstream root / anchor)
      OS_MONTHS    → 'outcome'    (downstream terminal sink)
      anything else→ 'expression' (midstream mRNA node)
    """
    if node_name.endswith("_mut"):
        return "mutation"
    if node_name == "OS_MONTHS":
        return "outcome"
    return "expression"


def _tier_border_colour(tier_label: str) -> str:
    """Map an accreditation tier label to a hex border colour."""
    tl = tier_label.upper()
    if "GOLD" in tl:
        return "#ca8a04"
    if "SILVER" in tl:
        return "#64748b"
    if "BRONZE" in tl:
        return "#c2410c"
    return "#94a3b8"   # UNACCREDITED / unknown


def _hex_to_rgba(hex_colour: str, alpha: float) -> str:
    """Convert a #rrggbb hex string to a valid rgba(r,g,b,alpha) CSS string."""
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ──────────────────────────────────────────────────────────────────────────────
# 1. CAUSAL DAG
# ──────────────────────────────────────────────────────────────────────────────

def build_plotly_dag(causal_engine, gene_symbols: list,
                     min_stability: float = 0.0) -> go.Figure:
    """
    Renders the causal DAG as an interactive Plotly figure.

    Args:
        causal_engine : MedVerifyCausalEngine instance (carries .report and
                        .feature_names attributes).
        gene_symbols  : List of plain HUGO symbols used to build the colour
                        palette via PALETTE_ENGINE.
        min_stability : Minimum bootstrap stability threshold; edges below this
                        value are hidden.

    Returns:
        go.Figure
    """
    report = causal_engine.report
    edges  = report["causal_results"]["edges"]
    nodes  = report["causal_results"]["causal_order"]

    palette = PALETTE_ENGINE.generate(gene_symbols)

    # ── Filter by stability ────────────────────────────────────────────────
    visible_edges = [
        e for e in edges
        if e.get("bootstrap_stability", 1.0) >= min_stability
    ]

    # ── Simple layered layout (mutations → expression → outcome) ──────────
    mut_nodes  = [n for n in nodes if n.endswith("_mut")]
    expr_nodes = [n for n in nodes if not n.endswith("_mut") and n != "OS_MONTHS"]
    sink_nodes = [n for n in nodes if n == "OS_MONTHS"]

    pos = {}
    layers = [mut_nodes, expr_nodes, sink_nodes]
    for layer_idx, layer in enumerate(layers):
        x = layer_idx / max(len(layers) - 1, 1)
        for node_idx, node in enumerate(layer):
            y = node_idx / max(len(layer) - 1, 1) if len(layer) > 1 else 0.5
            pos[node] = (x, y)

    # ── Edge traces ────────────────────────────────────────────────────────
    edge_traces = []
    for e in visible_edges:
        cause, effect = e["cause"], e["effect"]
        if cause not in pos or effect not in pos:
            continue
        x0, y0 = pos[cause]
        x1, y1 = pos[effect]
        stab    = e.get("bootstrap_stability", None)
        coef    = e.get("coef", 0.0)
        direction = e.get("direction", "activates")

        line_colour = "#059669" if direction == "activates" else "#dc2626"
        line_width  = 1.5 + abs(coef) * 3

        hover = (
            f"<b>{cause} → {effect}</b><br>"
            f"Coefficient: {coef:.4f}<br>"
            f"Direction: {direction}<br>"
            f"Bootstrap stability: {stab:.3f}" if stab is not None
            else f"<b>{cause} → {effect}</b><br>Coefficient: {coef:.4f}"
        )

        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=line_colour, width=line_width),
                hoverinfo="text",
                hovertext=hover,
                showlegend=False,
            )
        )

    # ── Node trace ─────────────────────────────────────────────────────────
    node_x, node_y, node_text, node_hover, node_colours, node_sizes = \
        [], [], [], [], [], []

    for node in nodes:
        if node not in pos:
            continue
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)
        node_hover.append(f"<b>{node}</b><br>Tier: {_node_tier(node)}")
        node_colours.append(palette.get(node, "#94a3b8"))
        node_sizes.append(22 if node == "OS_MONTHS" else
                          18 if node.endswith("_mut") else 14)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(color=node_colours, size=node_sizes,
                    line=dict(color="#ffffff", width=2)),
        text=node_text,
        textposition="top center",
        textfont=dict(family="DM Mono, monospace", size=9, color="#334155"),
        hoverinfo="text",
        hovertext=node_hover,
        showlegend=False,
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=380,
        font=dict(family="DM Mono, monospace"),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 2. EVALUATION SCORECARD BAR CHART
# ──────────────────────────────────────────────────────────────────────────────

def build_evaluation_scorecard_chart(eval_scores: dict) -> go.Figure:
    """
    Horizontal bar chart of the three core evaluation scores:
    CII (Causal Instability Index), SDS (Shortcut Dependency Score),
    and CSR (Cross-Stratum Reproducibility).

    Args:
        eval_scores: dict from report["causal_results"]["evaluation_scores"]

    Returns:
        go.Figure
    """
    cii = eval_scores.get("causal_instability_index") or 0.0
    sds = eval_scores.get("shortcut_dependency_score") or 0.0
    csr_raw = eval_scores.get("cross_stratum_results") or {}
    csr = csr_raw.get("cross_stratum_reproducibility_score") or 0.0

    labels = ["CSR ↑", "SDS ↓", "CII ↓"]
    values = [csr, sds, cii]

    bar_colours = [
        "#059669" if csr > 0.75 else "#d97706" if csr > 0.5 else "#dc2626",
        "#dc2626" if sds > 0.6  else "#d97706" if sds > 0.35 else "#059669",
        "#dc2626" if cii > 0.5  else "#d97706" if cii > 0.25 else "#059669",
    ]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=bar_colours,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont=dict(family="DM Mono, monospace", size=11),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        margin=dict(l=10, r=50, t=10, b=10),
        xaxis=dict(range=[0, 1.1], showgrid=True, gridcolor="#e2e8f0",
                   tickfont=dict(family="DM Mono, monospace", size=9),
                   zeroline=False),
        yaxis=dict(tickfont=dict(family="DM Mono, monospace", size=10)),
        height=180,
        font=dict(family="DM Mono, monospace"),
        bargap=0.35,
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 3. ATTRITION FUNNEL CHART
# ──────────────────────────────────────────────────────────────────────────────

def build_attrition_funnel_chart(auditor_records: list) -> go.Figure:
    """
    Funnel chart showing sample counts at each adversarial attrition stage.

    Args:
        auditor_records: list of checkpoint dicts from the DataIntegrityAuditor.
                         Each dict must have at least 'stage', 'n_before', 'n_after'.

    Returns:
        go.Figure
    """
    if not auditor_records:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f8fafc",
            annotations=[dict(text="No attrition records available",
                              x=0.5, y=0.5, showarrow=False,
                              font=dict(family="DM Mono, monospace",
                                        size=11, color="#94a3b8"))],
            height=280,
        )
        return fig

    stages = [r["stage"] for r in auditor_records]
    counts  = [r["n_after"] for r in auditor_records]

    # Prepend the n_before of the first record as the "raw input" stage
    if auditor_records[0].get("n_before", 0) > 0:
        stages = ["Raw input"] + stages
        counts  = [auditor_records[0]["n_before"]] + counts

    colours = ["#0284c7"] + [
        "#059669" if counts[i] == counts[i - 1] else "#f59e0b"
        for i in range(1, len(counts))
    ]

    fig = go.Figure(go.Funnel(
        y=stages,
        x=counts,
        textinfo="value+percent initial",
        marker=dict(color=colours),
        textfont=dict(family="DM Mono, monospace", size=10),
        connector=dict(line=dict(color="#cbd5e1", width=1)),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        margin=dict(l=10, r=10, t=10, b=10),
        height=280,
        font=dict(family="DM Mono, monospace"),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 4. CROSS-STRATUM REPRODUCIBILITY MATRIX HEATMAP
# ──────────────────────────────────────────────────────────────────────────────

def build_csrm_heatmap(csrm_data, feature_names: list) -> go.Figure:
    """
    Heatmap of the Cross-Stratum Reproducibility Matrix (CSRM).

    Args:
        csrm_data    : 2-D array-like or list-of-lists (features × features).
        feature_names: List of feature name strings for axis labels.

    Returns:
        go.Figure
    """
    matrix = np.array(csrm_data, dtype=float)
    n      = matrix.shape[0]

    # Trim feature_names to matrix size in case of mismatch
    labels = list(feature_names)[:n]
    if len(labels) < n:
        labels += [f"feat_{i}" for i in range(len(labels), n)]

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=labels,
        y=labels,
        colorscale=[
            [0.0,  "#fef2f2"],
            [0.25, "#fca5a5"],
            [0.5,  "#fbbf24"],
            [0.75, "#6ee7b7"],
            [1.0,  "#059669"],
        ],
        zmin=0, zmax=1,
        colorbar=dict(
            title=dict(text="Reprod.", font=dict(family="DM Mono, monospace", size=9)),
            tickfont=dict(family="DM Mono, monospace", size=9),
            thickness=12,
        ),
        hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(tickfont=dict(family="DM Mono, monospace", size=8),
                   tickangle=-45),
        yaxis=dict(tickfont=dict(family="DM Mono, monospace", size=8)),
        height=320,
        font=dict(family="DM Mono, monospace"),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 5. MODEL RELIABILITY SCORECARD (EMV)
# ──────────────────────────────────────────────────────────────────────────────

def build_model_reliability_scorecard(emv: dict, feature_names: list) -> go.Figure:
    """
    Radar + bar composite showing the three EMV reliability axes:
    SSI (Shortcut Sparing Index), VR (Volatility Rating),
    and SD (Strata Delta).

    Args:
        emv          : External Model Validator result dict.
        feature_names: Feature names (used for hover context).

    Returns:
        go.Figure (radar chart)
    """
    ssi = emv.get("shortcut_sparing_index", 0.0) or 0.0
    vr  = emv.get("volatility_rating",      0.0) or 0.0
    sd  = emv.get("strata_delta",           0.0) or 0.0

    # Invert VR and SD so "higher = better" on all axes
    vr_inv = max(0.0, 1.0 - vr)
    sd_inv = max(0.0, 1.0 - sd)

    categories = ["SSI ↑", "1−VR ↑", "1−SD ↑"]
    values     = [ssi, vr_inv, sd_inv]
    # Close the polygon
    values_closed     = values + [values[0]]
    categories_closed = categories + [categories[0]]

    tier_label = emv.get("accreditation_tier", "UNACCREDITED")
    line_colour = _tier_border_colour(tier_label)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor=_hex_to_rgba(line_colour, 0.10),
        line=dict(color=line_colour, width=2),
        name=emv.get("model_name", "Model"),
        hovertemplate="%{theta}: %{r:.3f}<extra></extra>",
    ))

    # Gold tier reference polygon
    gold_ref = [0.75, 1 - 0.15, 1 - 0.15]
    gold_ref_closed = gold_ref + [gold_ref[0]]
    fig.add_trace(go.Scatterpolar(
        r=gold_ref_closed,
        theta=categories_closed,
        mode="lines",
        line=dict(color="#ca8a04", width=1, dash="dot"),
        name="Gold threshold",
        hoverinfo="skip",
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="#f8fafc",
            radialaxis=dict(
                visible=True, range=[0, 1],
                tickfont=dict(family="DM Mono, monospace", size=8),
                gridcolor="#e2e8f0",
            ),
            angularaxis=dict(
                tickfont=dict(family="DM Mono, monospace", size=10),
                gridcolor="#e2e8f0",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(family="DM Mono, monospace", size=9),
                    orientation="h", y=-0.15),
        margin=dict(l=30, r=30, t=30, b=40),
        height=320,
        font=dict(family="DM Mono, monospace"),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 6. ACCREDITATION CURVE (SSI × VR PHASE-SPACE SCATTER)
# ──────────────────────────────────────────────────────────────────────────────

def build_accreditation_curve_chart(live_ssi=None, live_vr=None,
                                    live_name: str = "Uploaded Model") -> go.Figure:
    """
    SSI × VR phase-space scatter with Gold / Silver / Bronze decision-boundary
    overlays and all LEADERBOARD_ARCHETYPES plotted as reference points.

    Args:
        live_ssi  : SSI of the user's uploaded model (float or None).
        live_vr   : VR of the user's uploaded model (float or None).
        live_name : Display name for the live model point.

    Returns:
        go.Figure
    """
    fig = go.Figure()

    # ── Tier boundary rectangles ───────────────────────────────────────────
    tier_zones = [
        # (ssi_min, vr_max, fill_colour, label)
        (0.75, 0.15, "rgba(202,138,4,0.07)",  "GOLD"),
        (0.60, 0.30, "rgba(100,116,139,0.07)", "SILVER"),
        (0.40, 0.45, "rgba(194,65,12,0.07)",   "BRONZE"),
    ]
    for ssi_min, vr_max, fill, label in tier_zones:
        fig.add_shape(
            type="rect",
            x0=ssi_min, x1=1.02,
            y0=0,       y1=vr_max,
            fillcolor=fill,
            line=dict(color=fill.replace("0.07", "0.35"), width=1, dash="dot"),
            layer="below",
        )
        fig.add_annotation(
            x=ssi_min + 0.01, y=vr_max - 0.01,
            text=label,
            showarrow=False,
            font=dict(family="DM Mono, monospace", size=8,
                      color=_tier_border_colour(label + " TIER")),
            xanchor="left", yanchor="top",
        )

    # ── Archetype scatter ──────────────────────────────────────────────────
    arch_ssi   = [a["shortcut_sparing_index"] for a in LEADERBOARD_ARCHETYPES]
    arch_vr    = [a["volatility_rating"]      for a in LEADERBOARD_ARCHETYPES]
    arch_names = [a["model_name"]             for a in LEADERBOARD_ARCHETYPES]
    arch_tiers = [a["accreditation_tier"]     for a in LEADERBOARD_ARCHETYPES]
    arch_colours = [_tier_border_colour(t) for t in arch_tiers]

    fig.add_trace(go.Scatter(
        x=arch_ssi,
        y=arch_vr,
        mode="markers+text",
        marker=dict(color=arch_colours, size=10, symbol="circle",
                    line=dict(color="#ffffff", width=1.5)),
        text=arch_names,
        textposition="top center",
        textfont=dict(family="DM Mono, monospace", size=8, color="#475569"),
        name="Archetypes",
        hovertemplate="<b>%{text}</b><br>SSI: %{x:.3f}<br>VR: %{y:.3f}<extra></extra>",
    ))

    # ── Live model point ───────────────────────────────────────────────────
    if live_ssi is not None and live_vr is not None:
        fig.add_trace(go.Scatter(
            x=[live_ssi],
            y=[live_vr],
            mode="markers+text",
            marker=dict(color="#0284c7", size=14, symbol="star",
                        line=dict(color="#ffffff", width=2)),
            text=[live_name],
            textposition="top center",
            textfont=dict(family="DM Mono, monospace", size=9, color="#0284c7"),
            name=live_name,
            hovertemplate=(
                f"<b>{live_name}</b><br>"
                "SSI: %{x:.3f}<br>VR: %{y:.3f}<extra></extra>"
            ),
        ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        xaxis=dict(
            title=dict(text="SSI (Shortcut Sparing Index) ↑",
                       font=dict(family="DM Mono, monospace", size=10)),
            range=[0, 1.05],
            gridcolor="#e2e8f0",
            tickfont=dict(family="DM Mono, monospace", size=9),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="VR (Volatility Rating) ↓",
                       font=dict(family="DM Mono, monospace", size=10)),
            range=[0, 1.05],
            gridcolor="#e2e8f0",
            tickfont=dict(family="DM Mono, monospace", size=9),
            zeroline=False,
        ),
        legend=dict(font=dict(family="DM Mono, monospace", size=9),
                    orientation="h", y=-0.18),
        margin=dict(l=50, r=20, t=20, b=60),
        height=380,
        font=dict(family="DM Mono, monospace"),
    )
    return fig