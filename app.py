import os
from datetime import datetime

import joblib
import streamlit as st

from database import init_db, add_complaint, get_all_complaints, upvote

st.set_page_config(page_title="CampusVoice", page_icon="📢", layout="wide")

init_db()
os.makedirs("uploads", exist_ok=True)

LOCATIONS = [
    "Library", "Block A", "Block B", "Computer Lab", "Physics Lab",
    "Canteen", "Hostel", "Main Gate", "Classroom", "Seminar Hall", "Other",
]


@st.cache_resource
def load_models():
    cat_model = joblib.load("models/category_model.joblib")
    pri_model = joblib.load("models/priority_model.joblib")
    return cat_model, pri_model


def predict(text):
    cat_model, pri_model = load_models()
    cat = cat_model.predict([text])[0]
    cat_conf = float(cat_model.predict_proba([text]).max())
    pri = pri_model.predict([text])[0]
    pri_conf = float(pri_model.predict_proba([text]).max())
    return cat, cat_conf, pri, pri_conf


# Session state: is session me kin complaints ko upvote kiya
if "upvoted" not in st.session_state:
    st.session_state.upvoted = set()

st.title("📢 CampusVoice")
st.caption("Report. Track. Resolve.")

tab1, tab2 = st.tabs(["📝 Submit Complaint", "📋 All Complaints"])

# ---------------- TAB 1: Submit ----------------
with tab1:
    st.subheader("Naya complaint darj karo")
    with st.form("complaint_form", clear_on_submit=True):
        name = st.text_input("Aapka naam")
        title = st.text_input("Complaint ka title")
        description = st.text_area("Problem detail me likho", height=120)
        location = st.selectbox("Location", LOCATIONS)
        image = st.file_uploader("Photo upload karo (optional)", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("Submit")

    if submitted:
        if not name.strip() or not description.strip():
            st.error("Naam aur description zaroori hai.")
        else:
            image_path = ""
            if image is not None:
                fname = datetime.now().strftime("%Y%m%d_%H%M%S_") + image.name
                image_path = os.path.join("uploads", fname)
                with open(image_path, "wb") as f:
                    f.write(image.getbuffer())

            full_text = f"{title}. {description} in {location}"
            cat, cat_conf, pri, pri_conf = predict(full_text)

            cid = add_complaint(name, title, description, location, image_path,
                                cat, pri, cat_conf, pri_conf)

            st.success(f"Complaint #{cid} submit ho gayi!")
            st.info(
                f"🤖 AI Prediction: Category = **{cat}** ({cat_conf:.0%}), "
                f"Priority = **{pri}** ({pri_conf:.0%})"
            )

# ---------------- TAB 2: All complaints ----------------
with tab2:
    st.subheader("Saari complaints")
    complaints = get_all_complaints()

    if not complaints:
        st.write("Abhi koi complaint nahi hai.")

    for c in complaints:
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"**#{c['id']} - {c['title'] or 'No title'}**")
                st.write(c["description"])
                st.caption(
                    f"📍 {c['location']} | 🏷️ {c['final_category']} | "
                    f"⚠️ {c['final_priority']} | 🏢 {c['department']} | "
                    f"Status: **{c['status']}** | 🕒 {c['created_at']}"
                )
                if c["resolution"]:
                    st.success(f"Resolution: {c['resolution']}")
                if c["image_path"] and os.path.exists(c["image_path"]):
                    st.image(c["image_path"], width=250)
            with right:
                st.metric("Upvotes", c["upvotes"])
                already = c["id"] in st.session_state.upvoted
                if st.button("👍 Upvote", key=f"up_{c['id']}", disabled=already):
                    upvote(c["id"])
                    st.session_state.upvoted.add(c["id"])
                    st.rerun()