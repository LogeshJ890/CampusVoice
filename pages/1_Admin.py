import streamlit as st
import json
import os
import joblib

from database import init_db, get_all_complaints, admin_update

st.set_page_config(page_title="CampusVoice Admin", page_icon="🛠️", layout="wide")
init_db()

CATEGORIES = ["Wi-Fi/Network", "Infrastructure", "Lab Equipment", "Cleanliness", "Facilities"]
PRIORITIES = ["High", "Medium", "Low"]
STATUSES = ["Pending", "In Progress", "Resolved"]
DEPARTMENTS = [
    "Unassigned", "IT Department", "Civil/Maintenance", "Lab In-charge",
    "Housekeeping", "Administration",
]

# Simple admin login (prototype ke liye, real project me secure auth use hota hai)
ADMIN_PASSWORD = "admin123"

st.title("🛠️ Admin Dashboard")

if "admin_ok" not in st.session_state:
    st.session_state.admin_ok = False

if not st.session_state.admin_ok:
    pwd = st.text_input("Admin password", type="password")
    if st.button("Login"):
        if pwd == ADMIN_PASSWORD:
            st.session_state.admin_ok = True
            st.rerun()
        else:
            st.error("Galat password.")
    st.stop()


# ---------- Retraining ----------
st.subheader("🔁 Model Retraining")
if st.button("Retrain model on verified complaints"):
    from retrain import run_retraining
    with st.spinner("Training chal rahi hai..."):
        info = run_retraining()
    st.cache_resource.clear()  # naya model load ho
    st.success(f"Retraining done! Verified complaints used: {info['verified_used']}")
    st.json(info["results"])

if os.path.exists("models/retrain_info.json"):
    with open("models/retrain_info.json") as f:
        last = json.load(f)
    st.caption(f"Last retrained: {last['retrained_at']} | verified used: {last['verified_used']}")

st.divider()


# ---------- Filters ----------
complaints = get_all_complaints()

col1, col2, col3 = st.columns(3)
f_status = col1.selectbox("Status filter", ["All"] + STATUSES)
f_ver = col2.selectbox("Verification", ["All", "Verified", "Not verified"])
f_pri = col3.selectbox("Priority", ["All"] + PRIORITIES)

filtered = []
for c in complaints:
    if f_status != "All" and c["status"] != f_status:
        continue
    if f_ver == "Verified" and not c["verified"]:
        continue
    if f_ver == "Not verified" and c["verified"]:
        continue
    if f_pri != "All" and c["final_priority"] != f_pri:
        continue
    filtered.append(c)

st.write(f"Dikha rahe hain: **{len(filtered)}** / {len(complaints)} complaints")

# ---------- Complaint cards ----------
for c in filtered:
    badge = "✅ Verified" if c["verified"] else "⏳ Not verified"
    with st.expander(
        f"#{c['id']} | {c['title'] or 'No title'} | {c['final_priority']} | {c['status']} | {badge}"
    ):
        st.write(c["description"])
        st.caption(f"📍 {c['location']} | 👤 {c['student_name']} | 🕒 {c['created_at']} | 👍 {c['upvotes']}")
        st.caption(f"🤖 AI ne predict kiya: {c['predicted_category']} / {c['predicted_priority']}")

        with st.form(f"form_{c['id']}"):
            a, b = st.columns(2)
            cat = a.selectbox("Category", CATEGORIES,
                              index=CATEGORIES.index(c["final_category"]) if c["final_category"] in CATEGORIES else 0,
                              key=f"cat_{c['id']}")
            pri = b.selectbox("Priority", PRIORITIES,
                              index=PRIORITIES.index(c["final_priority"]) if c["final_priority"] in PRIORITIES else 1,
                              key=f"pri_{c['id']}")
            d, e = st.columns(2)
            dept = d.selectbox("Department", DEPARTMENTS,
                               index=DEPARTMENTS.index(c["department"]) if c["department"] in DEPARTMENTS else 0,
                               key=f"dept_{c['id']}")
            status = e.selectbox("Status", STATUSES,
                                 index=STATUSES.index(c["status"]) if c["status"] in STATUSES else 0,
                                 key=f"status_{c['id']}")
            resolution = st.text_area("Resolution details", value=c["resolution"] or "",
                                      key=f"res_{c['id']}")
            verified = st.checkbox("Verified (retraining me use hoga)",
                                   value=bool(c["verified"]), key=f"ver_{c['id']}")
            if st.form_submit_button("Save"):
                admin_update(c["id"], cat, pri, dept, status, resolution, verified)
                st.success("Update ho gaya!")
                st.rerun()