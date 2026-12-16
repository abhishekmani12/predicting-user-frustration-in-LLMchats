"""Streamlit UI for inspecting held-out LLM conversations and friction predictions."""

import pandas as pd
import streamlit as st

from charts import build_compare_fig, build_linear_meter_fig, build_trajectory_fig
from inference import (
    APP_DIR,
    MODEL_DISPLAY_NAMES,
    PLATFORMS,
    load_stage_bundle,
    load_test_scenarios,
    score_chat_history,
)


def init_state(scenarios):
    if "turn_pairs" in st.session_state:
        return
    first_key = next(iter(scenarios))
    sc0 = scenarios[first_key]
    st.session_state["turn_pairs"] = [tuple(p) for p in sc0["turns"]]
    st.session_state["active_provider"] = sc0["provider"]
    st.session_state["active_test_id"] = first_key
    st.session_state["active_stage"] = "sliding_window"
    st.session_state["active_model"] = "m4_v2_blend"
    st.session_state["active_onset_mode"] = False
    st.session_state["cum_override_on"] = False
    st.session_state["cum_override_val"] = 0.05


def render_sidebar(scenarios):
    scenario_keys = list(scenarios.keys())
    with st.sidebar:
        st.markdown("## STUDIO CONTROLS")
        side_tab = st.segmented_control(
            "Control Section",
            ["Saved Models", "Test Dataset"],
            default="Saved Models",
            label_visibility="collapsed",
            width="stretch",
        )
        if side_tab is None:
            side_tab = "Saved Models"

        if side_tab == "Saved Models":
            stage = st.radio(
                "Model Family",
                ["sliding_window", "fixed_window"],
                index=0 if st.session_state["active_stage"] == "sliding_window" else 1,
                format_func=lambda s: "Sliding Window (k=3)" if s == "sliding_window" else "Fixed Window (3->3)",
                horizontal=True,
                key="w_stage",
            )
            st.session_state["active_stage"] = stage
            bundle = load_stage_bundle(stage)
            model_keys = list(bundle["meta"]["models"].keys())
            cur_m = st.session_state["active_model"]
            default_idx = model_keys.index(cur_m) if cur_m in model_keys else len(model_keys) - 1
            selected_model = st.selectbox(
                "Saved Model",
                model_keys,
                index=default_idx,
                format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
                key=f"w_model_{stage}",
            )
            st.session_state["active_model"] = selected_model
            st.session_state["active_onset_mode"] = st.checkbox(
                "Use Strict Onset Cutoff",
                value=st.session_state["active_onset_mode"],
                key="w_onset_mode",
            )
            minfo = bundle["meta"]["models"][selected_model]
            st.markdown(
                f"<span class='amber-pill'>PR {minfo['val_pr_auc']:.3f}</span> "
                f"<span class='cream-pill'>ROC {minfo['val_roc_auc']:.3f}</span>",
                unsafe_allow_html=True,
            )
            if stage == "sliding_window":
                st.divider()
                st.session_state["cum_override_on"] = st.checkbox(
                    "Override Prior Friction Avg",
                    value=st.session_state["cum_override_on"],
                    key="w_cum_on",
                )
                if st.session_state["cum_override_on"]:
                    st.session_state["cum_override_val"] = st.slider(
                        "Prior Friction Avg",
                        0.0, 0.60, float(st.session_state["cum_override_val"]), 0.01,
                        key="w_cum_val",
                    )
        else:
            prov_filter = st.selectbox("Provider", ["All Providers"] + list(PLATFORMS.keys()), key="td_provider_filter")
            st.caption("Held-out 10% validation split — turn-level emotion labels included.")

            filtered = scenario_keys if prov_filter == "All Providers" else [k for k, v in scenarios.items() if v["provider"] == prov_filter]
            cur_id = st.session_state.get("active_test_id")
            default_sc_idx = filtered.index(cur_id) if cur_id in filtered else 0
            sel_key = f"td_chat_{prov_filter}"
            st.selectbox("Held-Out Test Chat", filtered, index=default_sc_idx, key=sel_key)

            def _load_chat():
                key = st.session_state.get(sel_key)
                if key in scenarios:
                    sc = scenarios[key]
                    st.session_state["turn_pairs"] = [tuple(p) for p in sc["turns"]]
                    st.session_state["active_provider"] = sc["provider"]
                    st.session_state["active_test_id"] = key

            def _clear_chat():
                st.session_state["turn_pairs"] = []
                st.session_state["active_test_id"] = None

            c_load, c_clear = st.columns(2)
            c_load.button("Load Chat", width="stretch", on_click=_load_chat)
            c_clear.button("Clear Chat", width="stretch", on_click=_clear_chat)

        st.divider()
        active_id = st.session_state.get("active_test_id")
        if active_id:
            st.caption(f"Loaded: {active_id} ({len(st.session_state['turn_pairs'])} turns)")
        else:
            st.caption("No test chat loaded.")


def render_chat_window(active_provider):
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:2px;'>"
        "<b>CHAT WINDOW</b>"
        f"<span class='cream-pill' style='white-space:nowrap;'>{active_provider}</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Held-out test conversation on the left")

    with st.container(border=True, height="content", key="chat_window_frame"):
        if not st.session_state["turn_pairs"]:
            st.info("Load a held-out test chat from the sidebar to view turns.")
        for idx, (u_msg, a_msg) in enumerate(st.session_state["turn_pairs"], start=1):
            with st.chat_message("user"):
                st.markdown(f"**TURN {idx} · USER**\n\n{u_msg}")
            with st.chat_message("assistant"):
                st.markdown(f"**TURN {idx} · {active_provider.upper()}**\n\n{a_msg}")


def render_inference_panel(scenarios, stage, selected_model, onset_mode, platform):
    st.markdown(
        "<div style='display:flex;align-items:center;min-height:24px;margin-bottom:2px;'><b>LIVE INFERENCE READOUT</b></div>",
        unsafe_allow_html=True,
    )
    st.caption("Real-time next-3-turn friction inference on the right")

    turns = st.session_state["turn_pairs"]
    if not turns:
        st.info("Load a held-out test chat from the sidebar to run inference.")
        return

    active_sc = scenarios.get(st.session_state.get("active_test_id"))
    known_emos = None
    is_exact_test = False
    if active_sc and len(turns) >= len(active_sc["turns"]) and [tuple(t) for t in turns[:len(active_sc["turns"])]] == [tuple(t) for t in active_sc["turns"]]:
        known_emos = active_sc["turn_emos"]
        is_exact_test = (len(turns) == len(active_sc["turns"]))

    cum_ov = st.session_state["cum_override_val"] if (stage == "sliding_window" and st.session_state["cum_override_on"]) else None
    sel_row, scores_df, feat = score_chat_history(
        stage=stage, selected_model=selected_model, turn_pairs=turns,
        platform=platform, cum_fric_override=cum_ov, onset_mode=onset_mode, known_emos=known_emos,
    )

    if sel_row["alert"]:
        st.markdown(
            f"<div class='status-card status-alert'>"
            f"<div><b>SIG: FRICTION RISK</b><br><span style='font-size:0.84rem'>{sel_row['model']}</span></div>"
            f"<span class='banner-readout-alert'>{sel_row['prob']*100:.1f}% ≥ {sel_row['thresh']*100:.0f}%</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='status-card status-low'>"
            f"<div><b>SIG: LOW RISK</b><br><span style='font-size:0.84rem'>{sel_row['model']}</span></div>"
            f"<span class='banner-readout-low'>{sel_row['prob']*100:.1f}% &lt; {sel_row['thresh']*100:.0f}%</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if is_exact_test:
        gt_pill = "<span class='amber-pill'>ACTUAL NEXT 3 TURNS: FRICTION SPIKE</span>" if active_sc["actual_target_friction"] == 1 else "<span class='cream-pill'>ACTUAL NEXT 3 TURNS: CALM</span>"
        onset_tag = "<span class='hud-outline-pill'>NEW-ONSET (CALM PRIOR)</span>" if active_sc["is_onset"] else "<span class='hud-outline-pill'>PRIOR FRICTION PRESENT</span>"
        st.markdown(f"{gt_pill} &nbsp; {onset_tag}", unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("Friction Risk", f"{sel_row['prob']*100:.1f}%")
    k2.metric("Active Cutoff", f"{sel_row['thresh']*100:.0f}%")
    k3.metric("Elapsed Turns", f"{len(turns)}")

    st.plotly_chart(build_linear_meter_fig(sel_row["prob"], sel_row["thresh"], sel_row["model"]), width="stretch", theme=None)

    inf_view = st.segmented_control(
        "Inference Panel",
        ["Turn Trajectory", "All Models", "Detected Signals"],
        default="Turn Trajectory",
        label_visibility="collapsed",
        width="stretch",
    )
    if inf_view is None:
        inf_view = "Turn Trajectory"

    if inf_view == "Turn Trajectory":
        st.plotly_chart(build_trajectory_fig(turns, stage, selected_model, platform, onset_mode, known_emos=known_emos), width="stretch", theme=None)
    elif inf_view == "All Models":
        st.plotly_chart(build_compare_fig(scores_df, selected_model), width="stretch", theme=None)
    else:
        sig_df = pd.DataFrame([
            ("AI Apology in Latest Reply", "YES" if feat["ak_apology"] else "NO"),
            ("AI Concession in Latest Reply", "YES" if feat["ak_concession"] else "NO"),
            ("User Correction Cues", "YES" if feat["u_correction"] else "NO"),
            ("User Question Marks (?)", str(feat["u_qmarks"])),
            ("AI / User Length Ratio", f"{feat['ak_uk_ratio']:.2f}"),
            ("Latest Turn Friction", f"{feat['pref_fric_last']:.3f}"),
            ("Running Prior Friction Avg", f"{feat['cum_fric_mean']:.3f}"),
        ], columns=["Signal", "Value"])
        st.dataframe(sig_df, hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="LLM Friction Early-Warning Studio", layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"<style>{(APP_DIR / 'theme.css').read_text()}</style>", unsafe_allow_html=True)

    scenarios = load_test_scenarios()
    init_state(scenarios)
    render_sidebar(scenarios)

    stage = st.session_state["active_stage"]
    model_keys = list(load_stage_bundle(stage)["meta"]["models"].keys())
    selected_model = st.session_state["active_model"]
    if selected_model not in model_keys:
        selected_model = model_keys[0]
        st.session_state["active_model"] = selected_model

    active_provider = st.session_state["active_provider"]

    st.markdown(
        "<div class='top-hud-bar'>"
        "<span class='top-hud-title'>LLM FRICTION MONITOR</span>"
        f"<span class='hud-outline-pill'>{MODEL_DISPLAY_NAMES.get(selected_model, selected_model)}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    chat_col, infer_col = st.columns([1.08, 1.07], gap="large")
    with chat_col:
        render_chat_window(active_provider)
    with infer_col:
        render_inference_panel(
            scenarios, stage, selected_model,
            st.session_state["active_onset_mode"],
            PLATFORMS[active_provider],
        )


if __name__ == "__main__":
    main()
