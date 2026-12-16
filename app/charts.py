"""Plotly HUD charts for the friction monitor."""

import plotly.graph_objects as go

from inference import score_chat_history


def build_linear_meter_fig(prob, thresh, model_label):
    prob_pct = round(prob * 100, 1)
    cut_pct = round(thresh * 100, 1)
    bar_col = "#FF5733" if prob >= thresh else "#FFE484"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[100.0], y=["RISK"], orientation="h",
        marker=dict(color="#1C1104", line=dict(color="#7A4A09", width=1.5)),
        width=0.52, hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Bar(
        x=[prob_pct], y=["RISK"], orientation="h",
        marker=dict(color=bar_col, pattern=dict(shape="/", bgcolor="#1C1104", fgcolor=bar_col, size=8, solidity=0.68)),
        width=0.52,
        text=f" <b>{prob_pct:.1f}%</b>",
        textposition="outside",
        textfont=dict(color="#FFD56B", size=14),
        hovertemplate=f"Friction Risk: {prob_pct:.1f}%<extra></extra>",
        showlegend=False,
    ))
    fig.add_vline(x=cut_pct, line_color="#FFAE00", line_width=3, line_dash="solid")
    fig.add_annotation(
        x=cut_pct, y=0.45, yshift=14,
        text=f"<b>CUTOFF {cut_pct:.0f}%</b>", showarrow=False,
        bgcolor="#FFAE00", font=dict(color="#090602", size=10.5),
        borderpad=3,
    )
    fig.update_layout(
        title=dict(text=f"<b>FRICTION METER</b> · <span style='font-size:11px;color:#B36E10'>{model_label}</span>", font=dict(size=13, color="#FFD166")),
        barmode="overlay",
        xaxis=dict(range=[0, 118], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", showgrid=True, gridcolor="#2E1B05", zeroline=False, tickfont=dict(color="#C98212", size=11)),
        yaxis=dict(visible=False, range=[-0.55, 0.75]),
        height=135, margin=dict(l=10, r=15, t=42, b=24),
        paper_bgcolor="#090602", plot_bgcolor="#090602",
        font=dict(family="JetBrains Mono, monospace", color="#FFB830"),
    )
    return fig


def build_trajectory_fig(turn_pairs, stage, selected_model, platform, onset_mode, known_emos=None):
    turns_x, probs_y = [], []
    thresh_pct = 50.0
    for i in range(1, len(turn_pairs) + 1):
        sub_emos = known_emos[:i] if known_emos else None
        row, _, _ = score_chat_history(stage, selected_model, turn_pairs[:i], platform, onset_mode=onset_mode, only_model=selected_model, known_emos=sub_emos)
        turns_x.append(f"T{i}")
        probs_y.append(row["prob"] * 100)
        thresh_pct = row["thresh"] * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=turns_x, y=probs_y, mode="lines+markers+text",
        line=dict(color="#FFAE00", width=2.8),
        marker=dict(size=9, symbol="square", line=dict(width=1.5, color="#090602"), color=["#FF5733" if p >= thresh_pct else "#FFE484" for p in probs_y]),
        text=[f"<b>{p:.0f}%</b>" for p in probs_y], textposition="top center",
        textfont=dict(color="#FFD56B", size=11),
        showlegend=False,
    ))
    fig.add_hline(y=thresh_pct, line_dash="dash", line_color="#FF5733", annotation_text=f"CUTOFF {thresh_pct:.0f}%", annotation_position="bottom right", annotation_font=dict(color="#FF8A70", size=10.5))
    fig.update_yaxes(title_text="RISK %", range=[0, 110], gridcolor="#2E1B05", zerolinecolor="#593506", tickfont=dict(color="#C98212"))
    fig.update_xaxes(gridcolor="#2E1B05", tickfont=dict(color="#FFD166"))
    fig.update_layout(
        title="<b>RISK TRAJECTORY ACROSS TURNS</b>",
        height=255, margin=dict(l=52, r=20, t=42, b=32),
        paper_bgcolor="#090602", plot_bgcolor="#100A03",
        font=dict(family="JetBrains Mono, monospace", color="#FFB830"),
        hoverlabel=dict(bgcolor="#FFAE00", font=dict(color="#090602")),
    )
    return fig


def build_compare_fig(scores_df, selected_key):
    df_p = scores_df.sort_values("prob", ascending=True)
    colors = [
        ("#FF5733" if a else "#FFE484") if k == selected_key else "#7A4A09"
        for k, a in zip(df_p["key"], df_p["alert"])
    ]
    fig = go.Figure(go.Bar(
        x=df_p["prob"] * 100, y=df_p["model"], orientation="h",
        marker_color=colors,
        text=[f"<b>{p*100:.1f}%</b>" for p in df_p["prob"]],
        textposition="outside",
        textfont=dict(color="#FFD56B", size=11),
    ))
    fig.update_xaxes(title_text="PREDICTED RISK (%)", range=[0, 116], gridcolor="#2E1B05", tickfont=dict(color="#C98212"))
    fig.update_yaxes(tickfont=dict(color="#FFB830", size=11))
    fig.update_layout(
        title="<b>ALL SAVED MODELS COMPARISON</b>",
        height=310, margin=dict(l=245, r=25, t=42, b=38),
        paper_bgcolor="#090602", plot_bgcolor="#100A03",
        font=dict(family="JetBrains Mono, monospace", color="#FFB830"),
        hoverlabel=dict(bgcolor="#FFAE00", font=dict(color="#090602")),
    )
    return fig
