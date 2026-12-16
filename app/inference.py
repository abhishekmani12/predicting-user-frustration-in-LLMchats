"""Model loading, feature building, and inference logic for the friction monitor."""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.sparse import csr_matrix, hstack
from transformers import AutoModelForSequenceClassification, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
SAVED_ROOT = APP_DIR.parent / "saved_models"
BLEND_BUNDLE_DIR = SAVED_ROOT / "sliding_window" / "final_m4_v2_blend_bundle"
TEST_SCENARIOS_PATH = APP_DIR / "test_scenarios.json"

APOLOGY_WORDS = ("sorry", "apologize", "apologies", "my mistake")
CONCESSION_WORDS = ("you're right", "you are right", "good catch", "fair point")
CORRECTION_WORDS = ("no,", "wrong", "actually", "doesn't work", "does not work", "still ", "not what i")
FRIC_CUES = ("annoy", "frustrat", "wrong", "broken", "useless", "doesn't work", "does not work", "stop", "again", "why won't", "failed", "still ", "no,", "error")
POS_CUES = ("thank", "thanks", "awesome", "great", "perfect", "worked", "nice", "appreciate", "helpful")
CONF_CUES = ("?", "why", "how", "confused", "unclear", "what do you mean")

MODEL_DISPLAY_NAMES = {
    "complement_nb": "Complement Naive Bayes",
    "m1_logreg_tfidf": "L2 Regularized Logistic Regression",
    "m2_calibrated_linearsvm": "Calibrated Linear SVM",
    "m3_histgb": "Regularized HistGB",
    "m3_reg_v2_histgb": "Regularized HistGB",
    "m4_v2_blend": "Blended Model (DistilRoBERTa + HistGB)",
}

ALLOWED_MODELS = {
    "sliding_window": [
        "complement_nb",
        "m1_logreg_tfidf",
        "m2_calibrated_linearsvm",
        "m3_reg_v2_histgb",
        "m4_v2_blend",
    ],
    "fixed_window": [
        "complement_nb",
        "m1_logreg_tfidf",
        "m2_calibrated_linearsvm",
        "m3_histgb",
    ],
}

PLATFORMS = {
    "ChatGPT": "chatgpt",
    "Gemini": "gemini",
    "Grok": "grok",
    "Perplexity": "perplexity",
    "Claude": "claude",
}


@st.cache_data
def load_test_scenarios():
    with open(TEST_SCENARIOS_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_blend_bundle():
    import sklearn._loss._loss as sk_loss

    # Bridge sklearn 1.6.x pickle module path for HistGB
    sys.modules.setdefault("_loss", sk_loss)
    with open(BLEND_BUNDLE_DIR / "metadata.json") as f:
        bmeta = json.load(f)
    trans_dir = str(BLEND_BUNDLE_DIR / "transformer")
    tok = AutoTokenizer.from_pretrained(trans_dir)
    clf = AutoModelForSequenceClassification.from_pretrained(trans_dir)
    clf.eval()
    hgb = joblib.load(BLEND_BUNDLE_DIR / "histgb_model.joblib")
    return {"meta": bmeta, "tok": tok, "clf": clf, "hgb": hgb}


@st.cache_resource
def load_stage_bundle(stage="sliding_window"):
    sdir = SAVED_ROOT / stage
    prep = joblib.load(sdir / "preprocessor.joblib")
    with open(sdir / "metadata.json") as f:
        raw_meta = json.load(f)

    allowed = ALLOWED_MODELS.get(stage, list(raw_meta["models"].keys()))
    filtered_models = {}
    estimators = {}

    for key in allowed:
        if key == "m4_v2_blend" and stage == "sliding_window" and BLEND_BUNDLE_DIR.is_dir():
            bmeta = load_blend_bundle()["meta"]
            filtered_models[key] = {
                "feature_matrix": "blend_m4_v2",
                "thresh_main": bmeta["thresh_slide"],
                "thresh_onset": bmeta["thresh_onset"],
                "val_pr_auc": bmeta["val_1pc_slide_pr_auc"],
                "val_roc_auc": bmeta["val_1pc_slide_roc_auc"],
                "val_onset_pr_auc": bmeta["val_1pc_onset_pr_auc"],
            }
        elif key in raw_meta["models"]:
            info = raw_meta["models"][key]
            filtered_models[key] = info
            estimators[key] = joblib.load(sdir / info["file"])

    return {"prep": prep, "meta": {**raw_meta, "models": filtered_models}, "models": estimators}


def clean_for_tfidf(text):
    return " ".join((text or "").replace("<REDACTED>", " ").split())


def estimate_turn_emotions(user_texts):
    fric_s, pos_s, conf_s, neu_s = [], [], [], []
    for txt in user_texts:
        low = (txt or "").lower()
        fric = float(np.clip(0.02 + 0.12 * sum(w in low for w in FRIC_CUES) + low.count("!") * 0.06, 0.01, 0.88))
        pos = float(np.clip(0.02 + 0.18 * sum(w in low for w in POS_CUES), 0.01, 0.85))
        conf = float(np.clip(0.03 + 0.12 * sum(w in low for w in CONF_CUES), 0.02, 0.75))
        neu = float(np.clip(0.78 - 0.55 * max(fric, pos) - 0.25 * conf, 0.08, 0.92))
        fric_s.append(fric)
        pos_s.append(pos)
        conf_s.append(conf)
        neu_s.append(neu)
    return fric_s, pos_s, conf_s, neu_s


def resolve_turn_emotions(turn_pairs, known_emos=None):
    all_u = [clean_for_tfidf(u) for u, _ in turn_pairs]
    h_fric, h_pos, h_conf, h_neu = estimate_turn_emotions(all_u)
    if known_emos:
        for i in range(min(len(turn_pairs), len(known_emos))):
            h_fric[i], h_pos[i], h_conf[i], h_neu[i] = known_emos[i]
    return h_fric, h_pos, h_conf, h_neu


def build_feature_dict(turn_pairs, platform, cum_fric_override=None, known_emos=None):
    all_u = [clean_for_tfidf(u) for u, _ in turn_pairs]
    all_a = [clean_for_tfidf(a) for _, a in turn_pairs]
    all_fric, all_pos, all_conf, all_neu = resolve_turn_emotions(turn_pairs, known_emos)

    # Pad early prefixes (T1/T2 trajectory view) so the 3-turn feature schema stays valid
    while len(all_u) < 3:
        all_u.insert(0, all_u[0] if all_u else "")
        all_a.insert(0, all_a[0] if all_a else "")
        all_fric.insert(0, all_fric[0] if all_fric else 0.02)
        all_pos.insert(0, all_pos[0] if all_pos else 0.02)
        all_conf.insert(0, all_conf[0] if all_conf else 0.03)
        all_neu.insert(0, all_neu[0] if all_neu else 0.78)

    u_rec, a_rec = all_u[-3:], all_a[-3:]
    fric, pos, conf, neu = all_fric[-3:], all_pos[-3:], all_conf[-3:], all_neu[-3:]

    cum_fric_mean = float(np.mean(all_fric)) if cum_fric_override is None else float(cum_fric_override)
    cum_fric_max = float(max(max(all_fric), cum_fric_mean))
    cum_pos_mean = float(np.mean(all_pos))

    u_all_low = " ".join(u_rec).lower()
    a3_low = a_rec[2].lower()
    a3_len, u3_len = len(a_rec[2]), len(u_rec[2])
    a3_u3 = a3_len / max(1, u3_len)
    apology = int(any(w in a3_low for w in APOLOGY_WORDS))
    concession = int(any(w in a3_low for w in CONCESSION_WORDS))
    correction = int(any(w in u_all_low for w in CORRECTION_WORDS))
    words = re.findall(r"[a-zA-Z]{4,}", u_all_low)[:12]

    return {
        "platform": platform,
        "elapsed_turns": max(1, len(turn_pairs)),
        "prefix_user_text": " ".join(u_rec),
        "a_last_text": a_rec[2],
        "a3_text": a_rec[2],
        "prefix_summary": " , ".join(words),
        "pref_fric_mean": float(np.mean(fric)),
        "pref_fric_last": fric[2],
        "pref_fric_max": max(fric),
        "pref_fric_change": fric[2] - fric[0],
        "pref_fric_step": fric[2] - fric[1],
        "pref_pos_mean": float(np.mean(pos)),
        "pref_pos_last": pos[2],
        "pref_conf_mean": float(np.mean(conf)),
        "pref_conf_last": conf[2],
        "pref_neu_mean": float(np.mean(neu)),
        "cum_fric_mean": cum_fric_mean,
        "cum_fric_max": cum_fric_max,
        "cum_pos_mean": cum_pos_mean,
        "ak_len": a3_len,
        "a3_len": a3_len,
        "ak_uk_ratio": a3_u3,
        "a3_u3_ratio": a3_u3,
        "ak_apology": apology,
        "a3_apology": apology,
        "ak_concession": concession,
        "a3_concession": concession,
        "ai_mean_len": float(np.mean([len(x) for x in a_rec])),
        "uk_len": u3_len,
        "u3_len": u3_len,
        "u_len_change": u3_len - len(u_rec[0]),
        "u_qmarks": sum(x.count("?") for x in u_rec),
        "u_correction": correction,
        "_u_rec": u_rec,
        "_a_rec": a_rec,
        "_fric": fric,
        "_pos": pos,
        "_conf": conf,
        "_neu": neu,
    }


@st.cache_data(show_spinner=False)
def predict_blend_prob(turns_tuple, platform, cum_fric_override=None, known_emos_tuple=None):
    b = load_blend_bundle()
    bmeta, tok, clf, hgb = b["meta"], b["tok"], b["clf"], b["hgb"]
    feat = build_feature_dict(turns_tuple, platform, cum_fric_override, known_emos=known_emos_tuple)
    u1, u2, u3 = feat["_u_rec"]
    a1, a2, a3 = feat["_a_rec"]
    f1, f2, f3 = feat["_fric"]
    p1, p2, p3 = feat["_pos"]
    c1, c2, c3 = feat["_conf"]
    n3 = feat["_neu"][2]

    plat_one_hot = [1.0 if platform == p else 0.0 for p in bmeta["platform_cols"]]
    x_tab = np.array([[
        f1, f2, f3, p1, p2, p3, c1, c2, c3, n3,
        feat["elapsed_turns"], feat["cum_fric_mean"], feat["cum_fric_max"], feat["cum_pos_mean"],
        feat["a3_len"], feat["ak_uk_ratio"], feat["a3_apology"], feat["a3_concession"],
        feat["ai_mean_len"], feat["u3_len"], feat["u_len_change"], feat["u_qmarks"], feat["u_correction"],
        *plat_one_hot,
    ]], dtype=np.float32)
    p_hgb = float(hgb.predict_proba(x_tab)[0, 1])

    sep = tok.sep_token or "</s>"
    first_seg = (
        f"[{platform} | k={feat['elapsed_turns']} | cum_fric={feat['cum_fric_mean']:.2f}] "
        f"U_curr: {u3[:bmeta['u_curr_char_cap']]} {sep} AI_curr: {a3[:bmeta['a_curr_char_cap']]}"
    )
    second_seg = f"Earlier U_prev1: {u2[:300]} | AI_prev1: {a2[:250]} | U_prev2: {u1[:200]}"
    enc = tok(
        [first_seg], [second_seg],
        truncation=bmeta["truncation"], padding=True,
        max_length=bmeta["max_len"], return_tensors="pt",
    )
    with torch.no_grad():
        p_rob = float(torch.softmax(clf(**enc).logits, dim=-1)[0, 1].item())

    return float(bmeta["w_roberta"] * p_rob + bmeta["w_histgb"] * p_hgb)


def score_chat_history(stage, selected_model, turn_pairs, platform, cum_fric_override=None, onset_mode=False, only_model=None, known_emos=None):
    bundle = load_stage_bundle(stage)
    prep, meta, models = bundle["prep"], bundle["meta"], bundle["models"]
    feat = build_feature_dict(turn_pairs, platform, cum_fric_override, known_emos=known_emos)

    keys_to_score = [only_model] if only_model else list(meta["models"].keys())
    mats = {}
    if any(k != "m4_v2_blend" for k in keys_to_score):
        row_df = pd.DataFrame([feat])
        plat_vec = pd.get_dummies(row_df["platform"], dtype=float).reindex(columns=prep["platform_cols"], fill_value=0.0).values
        raw_num = np.hstack([row_df[prep["num_cols"]].values, plat_vec])
        xb3 = prep["sc_b3"].transform(row_df[prep["emo_cols"]])
        xn = prep["sc_num"].transform(raw_num)
        xmm = np.clip(prep["mm_scaler"].transform(raw_num), 0.0, None)

        xu = prep["vec_u"].transform(row_df["prefix_user_text"])
        xa = prep["vec_a"].transform(row_df[prep["ai_col"]])
        xkw = prep["vec_kw"].transform(row_df["prefix_summary"])

        xs = hstack([csr_matrix(xn), xu, xa, xkw])
        xnb = hstack([csr_matrix(xmm), xu, xa, xkw])
        xc = np.hstack([xn, prep["svd_u"].transform(xu), prep["svd_a"].transform(xa), prep["svd_kw"].transform(xkw)])
        mats = {"xb3": xb3, "xs": xs, "xnb": xnb, "xc": xc, "xcs": prep["sc_c"].transform(xc)}
        if "no_depth_keep_idx" in prep:
            mats["xc_nodepth"] = xc[:, prep["no_depth_keep_idx"]]

    turns_key = tuple((u, a) for u, a in turn_pairs)
    emos_key = tuple(tuple(float(v) for v in row) for row in known_emos) if known_emos else None
    rows = []
    for key in keys_to_score:
        info = meta["models"][key]
        if key == "m4_v2_blend":
            prob = predict_blend_prob(turns_key, platform, cum_fric_override, known_emos_tuple=emos_key)
        else:
            prob = float(models[key].predict_proba(mats[info["feature_matrix"]])[:, 1][0])
        thresh = float(info["thresh_onset"] if onset_mode else info["thresh_main"])
        rows.append({
            "key": key,
            "model": MODEL_DISPLAY_NAMES.get(key, key),
            "prob": prob,
            "thresh": thresh,
            "alert": prob >= thresh,
            "val_pr_auc": info["val_pr_auc"],
            "val_roc_auc": info["val_roc_auc"],
            "val_onset_pr_auc": info["val_onset_pr_auc"],
        })

    scores_df = pd.DataFrame(rows)
    sel_row = scores_df.loc[scores_df["key"] == selected_model].iloc[0].to_dict()
    return sel_row, scores_df, feat
