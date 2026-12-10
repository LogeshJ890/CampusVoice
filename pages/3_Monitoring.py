import json
import os

import pandas as pd
import streamlit as st

from database import init_db, get_prediction_logs, get_all_complaints

st.set_page_config(page_title="CampusVoice Monitoring", page_icon="📈", layout="wide")
init_db()

st.title("📈 Model Monitoring")

logs = get_prediction_logs()
if not logs:
    st.info("Abhi koi prediction log nahi hai. Pehle complaints submit karo.")
    st.stop()

df = pd.DataFrame(logs)

# ---------- Summary ----------
a, b, c = st.columns(3)
a.metric("Total predictions", len(df))
b.metric("Avg category confidence", f"{df['category_confidence'].mean():.0%}")
c.metric("Avg priority confidence", f"{df['priority_confidence'].mean():.0%}")

# ---------- Confidence trend ----------
st.subheader("Confidence over time")
trend = df.sort_values("id")[["category_confidence", "priority_confidence"]].reset_index(drop=True)
st.line_chart(trend)

# ---------- Low confidence ----------
THRESHOLD = 0.5
low = df[(df["category_confidence"] < THRESHOLD) | (df["priority_confidence"] < THRESHOLD)]
st.subheader(f"⚠️ Low-confidence predictions (< {THRESHOLD:.0%})")
st.write(f"{len(low)} predictions mein model unsure tha.")
if not low.empty:
    st.dataframe(
        low[["complaint_id", "text", "predicted_category", "category_confidence",
             "predicted_priority", "priority_confidence", "created_at"]],
        use_container_width=True, hide_index=True,
    )

# ---------- Drift / retrain signal ----------
st.subheader("🔁 Retraining signal")
comp = pd.DataFrame(get_all_complaints())
ver = comp[comp["verified"] == 1] if not comp.empty else comp

if ver.empty:
    st.info("Verified complaints nahi hain, live accuracy calculate nahi ho sakti.")
else:
    cat_acc = (ver["predicted_category"] == ver["final_category"]).mean()
    pri_acc = (ver["predicted_priority"] == ver["final_priority"]).mean()
    st.write(f"Live accuracy, category: **{cat_acc:.0%}**, priority: **{pri_acc:.0%}** ({len(ver)} verified)")
    if min(cat_acc, pri_acc) < 0.8:
        st.warning("Accuracy 80% se neeche hai. Admin page se model retrain karo.")
    else:
        st.success("Model theek chal raha hai.")

# ---------- Last retrain ----------
if os.path.exists("models/retrain_info.json"):
    with open("models/retrain_info.json") as f:
        st.subheader("Last retraining result")
        st.json(json.load(f))

# ---------- All logs ----------
with st.expander("Saare prediction logs"):
    st.dataframe(df, use_container_width=True, hide_index=True)