# app.py
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Optional: Altair for a small confidence chart (Streamlit includes it)
try:
    import altair as alt
except Exception:
    alt = None

# -------------------------------------------------
# Shim so joblib can unpickle the saved wrapper class
# (from train_price_classifier.py)
# -------------------------------------------------
class PriceRangeClassifier:
    def __init__(self, pipeline=None, label_encoder=None):
        self.pipeline = pipeline
        self.label_encoder = label_encoder
    def predict(self, X):
        preds = self.pipeline.predict(X)
        try:
            if self.label_encoder is not None:
                return self.label_encoder.inverse_transform(preds)
        except Exception:
            pass
        return preds
    def predict_proba(self, X):
        if hasattr(self.pipeline, "predict_proba"):
            proba = self.pipeline.predict_proba(X)
            return proba
        raise AttributeError("Underlying pipeline has no predict_proba")

# -----------------------------
# Page / Theme + CSS
# -----------------------------
st.set_page_config(page_title="CodeX Beverage: Price Prediction", page_icon="🥤", layout="wide")

st.markdown(
    """
    <style>
      :root {
        --card-bg: rgba(255,255,255,0.04);
        --card-bd: rgba(255,255,255,0.08);
      }
      .main .block-container {padding-top: 1.0rem; padding-bottom: 2.0rem; max-width: 1300px;}
      .brand-title {
        font-size: 2.4rem; font-weight: 800; letter-spacing: .5px; margin: .2rem 0 1.2rem 0;
        background: linear-gradient(90deg,#E2E8F0 0%,#8AB4F8 50%,#A78BFA 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center;
      }
      .pill {
        display:inline-flex; align-items:center; gap:.35rem; padding:.25rem .6rem; border-radius:999px;
        border:1px solid var(--card-bd); background:var(--card-bg); font-size:.76rem; font-weight:600;
      }
      .card {
        background: var(--card-bg); border:1px solid var(--card-bd); border-radius:14px; padding:18px 20px;
      }
      .result-card {
        background: var(--card-bg); border:1px solid var(--card-bd); border-radius:16px; padding:22px 24px;
        font-size: 1.05rem;
      }
      .section-title { font-size: 1.25rem; font-weight: 800; margin: .35rem 0 .6rem 0; }
      .muted { opacity: .8; }
      .stButton>button {
        font-weight: 700; padding: .6rem 1rem; border-radius: 12px; border:1px solid var(--card-bd);
        background: linear-gradient(180deg,#111827 0%,#0B1220 100%);
      }
      .metric-badge {
        display:flex; gap:.5rem; align-items:center; font-size:.85rem; padding:.35rem .6rem; border-radius:10px;
        border:1px solid var(--card-bd); background:var(--card-bg);
      }
      /* tighten expander */
      [data-testid="stExpander"] details {border-radius:12px; border:1px solid var(--card-bd); background:var(--card-bg);}
      [data-testid="stExpander"] summary {font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='brand-title'>CodeX Beverage: Price Prediction</div>", unsafe_allow_html=True)

# -----------------------------
# Sidebar (Model controls + metadata)
# -----------------------------
with st.sidebar:
    st.subheader("App Settings")
    demo_mode = st.toggle("Enable Demo Mode (fallback if model not found)", value=True)
    st.caption("Artifact expected (relative to app file):")
    st.code("models/best_model.pkl", language="text")

    # Show last train report if available
    report_path = os.path.join("models", "last_train_report.json")
    if os.path.exists(report_path):
        try:
            report = json.load(open(report_path, "r", encoding="utf-8"))
            st.markdown("**Model Snapshot**")
            cols = st.columns(2)
            with cols[0]:
                st.markdown(f"<div class='metric-badge'>Accuracy: <b>{report['metrics'].get('accuracy', '—'):.3f}</b></div>", unsafe_allow_html=True)
            with cols[1]:
                f1 = report["metrics"].get("f1_weighted", None)
                if f1 is not None:
                    st.markdown(f"<div class='metric-badge'>F1 (weighted): <b>{f1:.3f}</b></div>", unsafe_allow_html=True)
            st.caption(f"Trained on: `{report.get('dataset','—')}` • Rows used: `{report.get('rows_used','—')}`")
        except Exception:
            pass

# -----------------------------
# UI Options
# -----------------------------
AGE_MIN, AGE_MAX, AGE_DEFAULT = 18, 65, 28
GENDER_OPTS = ["M", "F", "Other"]
ZONE_OPTS = ["Urban", "Semi-Urban", "Rural"]
OCCUPATION_OPTS = ["Working Professional", "Student", "Self-employed", "Homemaker", "Retired", "Unemployed"]
INCOME_OPTS = ["<10L", "10L-20L", "20L-30L", "30L-50L", ">50L"]
FREQ_OPTS = ["0-2 times", "3-5 times", "6+ times"]
BRAND_OPTS = ["Newcomer", "Popular", "Premium"]
SIZE_OPTS = ["Small (250 ml)", "Medium (500 ml)", "Large (1 L)"]
AWARE_OPTS = ["0 to 1", "2 to 3", "4 to 5"]
REASON_OPTS = ["Price", "Taste", "Quality", "Availability", "Brand Image"]
FLAVOR_OPTS = ["Traditional", "Fruity", "Mint/Herbal", "Diet/Zero Sugar"]
CHANNEL_OPTS = ["Online", "Retail/General Store", "Supermarket", "Wholesale"]
PACK_OPTS = ["Simple", "Attractive", "Eco-friendly", "Premium"]
HEALTH_OPTS = ["Low (Not very concerned)", "Medium", "High"]
SITUATION_OPTS = ["Active (eg. Sports, gym)", "Social/Parties", "Work/Study", "Relaxing at home"]

# Map UI -> dataset columns you trained on
UI_TO_DS = {
    "Age": "age_group",
    "Gender": "gender",
    "Zone": "zone",
    "Occupation": "occupation",
    "Income Level (In L)": "income_levels",
    "Consume Frequency(weekly)": "consume_frequency(weekly)",
    "Current Brand": "current_brand",
    "Preferable Consumption Size": "preferable_consumption_size",
    "Awareness of other brands": "awareness_of_other_brands",
    "Reasons for choosing brands": "reasons_for_choosing_brands",
    "Flavor Preference": "flavor_preference",
    "Purchase Channel": "purchase_channel",
    "Packaging Preference": "packaging_preference",
    "Health Concerns": "health_concerns",
    "Typical Consumption Situations": "typical_consumption_situations",
}

def age_to_group(age: int) -> str:
    # Adjust labels if your CSV used different bins
    if age <= 24: return "18-24"
    if age <= 34: return "25-34"
    if age <= 44: return "35-44"
    if age <= 54: return "45-54"
    return "55-65"

# -----------------------------
# Load trained model
# -----------------------------
MODEL_PATH = os.path.join("models", "best_model.pkl")
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.warning(f"Found model file but couldn't load it: {e}")
    return None

_model = load_model()

# Simple demo fallback (returns a plausible bucket)
class DemoPriceModel:
    def predict(self, X_df: pd.DataFrame):
        base = 100.0
        inc = X_df.get("income_levels", pd.Series(["<10L"])).iloc[0]
        size = X_df.get("preferable_consumption_size", pd.Series(["Small (250 ml)"])).iloc[0]
        delta = {"<10L": -20, "10L-20L": 0, "20L-30L": 20, "30L-50L": 40, ">50L": 60}.get(inc, 0)
        delta += {"Small (250 ml)": 0, "Medium (500 ml)": 25, "Large (1 L)": 50}.get(size, 0)
        p = np.clip(base + delta, 50, 250)
        if p <= 100: return np.array(["50-100"])
        if p <= 150: return np.array(["100-150"])
        if p <= 200: return np.array(["150-200"])
        return np.array(["200-250"])
    def predict_proba(self, X_df):  # fake confidences for demo mode
        return np.array([[0.15, 0.55, 0.25, 0.05]])

def get_active_model():
    if _model is not None:   return _model, "trained"
    if demo_mode:            return DemoPriceModel(), "demo"
    return None, "missing"

model, model_kind = get_active_model()
st.markdown(f"<div class='pill'>Model: <b>{model_kind}</b></div>", unsafe_allow_html=True)
st.write("")

# -----------------------------
# Input grid
# -----------------------------
c1, c2, c3, c4 = st.columns(4, gap="large")

with c1:
    st.markdown("<div class='section-title'>Profile</div>", unsafe_allow_html=True)
    age = st.number_input("Age", min_value=AGE_MIN, max_value=AGE_MAX, value=AGE_DEFAULT, step=1)
    income = st.selectbox("Income Level (In L)", INCOME_OPTS)
    awareness = st.selectbox("Awareness of other brands", AWARE_OPTS)
    packaging = st.selectbox("Packaging Preference", PACK_OPTS)

with c2:
    st.markdown("<div class='section-title'>Behavior</div>", unsafe_allow_html=True)
    gender = st.selectbox("Gender", GENDER_OPTS)
    freq = st.selectbox("Consume Frequency(weekly)", FREQ_OPTS)
    reason = st.selectbox("Reasons for choosing brands", REASON_OPTS)
    health = st.selectbox("Health Concerns", HEALTH_OPTS)

with c3:
    st.markdown("<div class='section-title'>Context</div>", unsafe_allow_html=True)
    zone = st.selectbox("Zone", ZONE_OPTS)
    current_brand = st.selectbox("Current Brand", BRAND_OPTS)
    flavor = st.selectbox("Flavor Preference", FLAVOR_OPTS)
    situation = st.selectbox("Typical Consumption Situations", SITUATION_OPTS)

with c4:
    st.markdown("<div class='section-title'>Purchase</div>", unsafe_allow_html=True)
    occupation = st.selectbox("Occupation", OCCUPATION_OPTS)
    size = st.selectbox("Preferable Consumption Size", SIZE_OPTS)
    channel = st.selectbox("Purchase Channel", CHANNEL_OPTS)

# Build UI payload (for display)
ui_payload = {
    "Age": age, "Gender": gender, "Zone": zone, "Occupation": occupation,
    "Income Level (In L)": income, "Consume Frequency(weekly)": freq,
    "Current Brand": current_brand, "Preferable Consumption Size": size,
    "Awareness of other brands": awareness, "Reasons for choosing brands": reason,
    "Flavor Preference": flavor, "Purchase Channel": channel,
    "Packaging Preference": packaging, "Health Concerns": health,
    "Typical Consumption Situations": situation,
}

# Build dataset payload (what model expects)
ds_payload = {}
for ui_key, ds_key in UI_TO_DS.items():
    if ui_key == "Age":
        ds_payload[ds_key] = age_to_group(int(ui_payload[ui_key]))
    else:
        ds_payload[ds_key] = ui_payload[ui_key]
X_ds = pd.DataFrame([ds_payload])

st.write("")
go = st.button("Calculate Price Range")

def price_to_midpoint(label: str):
    try:
        lo, hi = label.replace("₹","").split("-")
        return (float(lo)+float(hi))/2
    except:
        return None

def make_conf_chart(labels, probs):
    if alt is None:  # fallback
        df = pd.DataFrame({"range": labels, "probability": probs})
        st.dataframe(df.sort_values("probability", ascending=False).head(3), use_container_width=True)
        return
    df = pd.DataFrame({"range": labels, "probability": probs})
    top = df.sort_values("probability", ascending=False).head(3)
    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusBottomLeft=6)
        .encode(x=alt.X("probability:Q", axis=alt.Axis(format="%")),
                y=alt.Y("range:N", sort="-x"),
                tooltip=[alt.Tooltip("range:N"), alt.Tooltip("probability:Q", format=".1%")])
        .properties(height=110)
    )
    st.altair_chart(chart, use_container_width=True)

# -----------------------------
# Predict & Display
# -----------------------------
if go:
    if model is None:
        st.error("No trained model found and Demo Mode is off. Add `models/best_model.pkl`.")
        st.stop()

    try:
        y_pred = model.predict(X_ds)
        label = str(y_pred[0])
        midpoint = price_to_midpoint(label)

        st.markdown("### Result")
        st.markdown(
            f"<div class='result-card'><strong>Predicted Price Range:</strong> {label}"
            + (f"<br><span class='muted'>Midpoint ≈ ₹{midpoint:.0f}</span>" if midpoint else "")
            + "</div>",
            unsafe_allow_html=True,
        )

        # Confidence (Top-3)
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_ds)[0]
                # If wrapper has label_encoder, get original order of classes
                classes = getattr(getattr(model, "label_encoder", None), "classes_", None)
                if classes is None:
                    classes = [f"class_{i}" for i in range(len(proba))]
                st.caption("Confidence (Top-3)")
                make_conf_chart(classes, proba)
            except Exception:
                pass

        # Download JSON report (inputs + prediction)
        export = {
            "ui_payload": ui_payload,
            "dataset_payload": ds_payload,
            "prediction": {"price_range": label, "midpoint_estimate": midpoint},
            "model_kind": model_kind,
        }
        st.download_button(
            label="Download JSON report",
            data=json.dumps(export, indent=2),
            file_name="codex_price_prediction.json",
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("See input payloads (debug)"):
            st.write("UI payload:"); st.json(ui_payload)
            st.write("Dataset payload:"); st.json(ds_payload)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.exception(e)

