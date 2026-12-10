import pandas as pd
import streamlit as st

from database import init_db, get_all_complaints

st.set_page_config(page_title="CampusVoice Analytics", page_icon="📊", layout="wide")
init_db()

st.title("📊 Analytics Dashboard")

complaints = get_all_complaints()

if not complaints:
    st.info("Abhi koi data nahi hai. Pehle kuch complaints submit karo.")
    st.stop()

df = pd.DataFrame(complaints)

# ---------- Top metrics ----------
total = len(df)
pending = int((df["status"] == "Pending").sum())
in_progress = int((df["status"] == "In Progress").sum())
resolved = int((df["status"] == "Resolved").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Complaints", total)
m2.metric("Pending", pending)
m3.metric("In Progress", in_progress)
m4.metric("Resolved", resolved)

st.divider()

# ---------- Charts ----------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Most reported issues (Category)")
    st.bar_chart(df["final_category"].value_counts())

with c2:
    st.subheader("Priority distribution")
    st.bar_chart(df["final_priority"].value_counts())

c3, c4 = st.columns(2)

with c3:
    st.subheader("Department-wise complaints")
    st.bar_chart(df["department"].value_counts())

with c4:
    st.subheader("Status-wise complaints")
    st.bar_chart(df["status"].value_counts())

st.divider()

# ---------- Department-wise table ----------
st.subheader("Department-wise statistics")
dept_stats = (
    df.groupby("department")
    .agg(
        total=("id", "count"),
        pending=("status", lambda s: (s == "Pending").sum()),
        in_progress=("status", lambda s: (s == "In Progress").sum()),
        resolved=("status", lambda s: (s == "Resolved").sum()),
    )
    .reset_index()
)
st.dataframe(dept_stats, use_container_width=True, hide_index=True)

st.divider()

# ---------- Model quality (AI vs Admin) ----------
st.subheader("🤖 Model performance on live data (AI vs Admin-verified)")
ver = df[df["verified"] == 1]

if ver.empty:
    st.info("Abhi koi verified complaint nahi hai. Admin page se kuch complaints verify karo.")
else:
    cat_acc = (ver["predicted_category"] == ver["final_category"]).mean()
    pri_acc = (ver["predicted_priority"] == ver["final_priority"]).mean()
    a, b, c = st.columns(3)
    a.metric("Verified complaints", len(ver))
    b.metric("Category accuracy (live)", f"{cat_acc:.0%}")
    c.metric("Priority accuracy (live)", f"{pri_acc:.0%}")
    st.caption("Ye wo percentage hai jahan AI ki prediction admin ke final label se match hui.")