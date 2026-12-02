"""Clinic screens: login, patients, admin, and saving a visit for the selected patient."""
import altair as alt
import pandas as pd
import streamlit as st

from store import Store, get_secret

YES_NO = {"unknown": None, "no": False, "yes": True}
PREGNANT_LABEL = {None: "unknown", False: "no", True: "yes"}


@st.cache_resource
def store() -> Store:
    s = Store()
    s.ensure_admin(get_secret("ADMIN_USERNAME"), get_secret("ADMIN_PASSWORD"))
    return s


def login_screen():
    st.title("MediLink AI")
    if not store().has_users():
        st.error("No accounts yet. Set ADMIN_USERNAME and ADMIN_PASSWORD in the secrets and reload.")
        return
    with st.form("login"):
        username, password = st.text_input("Username"), st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            user, message = store().login(username, password)
            if user:
                st.session_state.user = user
                st.rerun()
            st.error(message)


def logout():
    store().log(st.session_state.user["username"], "logout")
    st.session_state.clear()


def go(page: str):
    st.session_state.page = page
    st.session_state.pop("case", None)


def open_patient(patient_id: int):
    if st.session_state.get("patient_id") != patient_id:
        st.session_state.pop("case", None)  # another patient, so a fresh consultation
    st.session_state.patient_id = patient_id


def require_patient() -> dict | None:
    """The selected patient, or a prompt to choose one."""
    pid = st.session_state.get("patient_id")
    if pid is None:
        st.info("Select or create a patient on the Patients page first.")
        return None
    return store().patient(pid)


def save_visit(kind: str, data: dict, model_version: str, notes: str = "", diagnosis=None, in_top3=None):
    ss = st.session_state
    visit = store().add_visit(ss.user, ss.patient_id, kind, data, model_version, notes, diagnosis, in_top3)
    st.success(f"Saved to the patient's record (visit {visit}).")


def patients_page():
    st.header("Patients")
    found = store().patients(st.text_input("Search by name or phone"))[:50]
    by_id = {p["id"]: p for p in found}
    current = st.session_state.get("patient_id")
    if found:
        choice = st.selectbox("Patient", list(by_id), index=list(by_id).index(current) if current in by_id else None,
                              format_func=lambda i: f"{by_id[i]['name']} · {by_id[i]['age'] or '?'} y · {by_id[i]['sex'] or '?'}",
                              placeholder="Select a patient")
        if choice is not None:
            open_patient(choice)
    else:
        st.caption("No patients found.")
    with st.expander("Create patient", expanded=not found):
        with st.form("create"):
            name = st.text_input("Name")
            a, b, c, d = st.columns(4)
            age, sex = a.number_input("Age", 0, 120, value=None), b.selectbox("Sex", ["female", "male"])
            phone, pregnant = c.text_input("Phone"), d.selectbox("Pregnant", list(YES_NO))
            if st.form_submit_button("Create") and name.strip():
                open_patient(store().add_patient(st.session_state.user, name, phone, age, sex, YES_NO[pregnant]))
                st.rerun()
    if st.session_state.get("patient_id") is not None:
        patient_view()


def patient_view():
    ss = st.session_state
    p = store().patient(ss.patient_id)
    if ss.get("viewed") != p["id"]:  # log a view once, not on every widget click
        store().log(ss.user["username"], "patient_view", f"patient {p['id']}")
        ss.viewed = p["id"]
    st.subheader(p["name"])
    st.caption(f"Age {p['age'] or 'unknown'} · {p['sex'] or 'sex unknown'} · pregnant: {PREGNANT_LABEL[p['pregnant']]}"
               f" · phone {p['phone'] or 'none'}")
    visits = store().visits(p["id"])
    if visits:
        st.table(pd.DataFrame([{"date": v["created"].strftime("%Y-%m-%d %H:%M"), "type": v["kind"],
                                "triage": v["data"].get("triage", ""),
                                "top diagnosis": (v["data"].get("top3") or [{}])[0].get("disease", ""),
                                "doctor's decision": v["diagnosis"] or "", "model": v["model_version"]}
                               for v in visits]))
        trend = pd.DataFrame([(v["created"], v["data"]["news2_total"]) for v in visits
                              if v["data"].get("news2_total") is not None], columns=["time", "NEWS2"])
        if not trend.empty:
            st.caption("NEWS2 over visits")
            st.altair_chart(alt.Chart(trend).mark_line(point=True).encode(
                x="time:T", y=alt.Y("NEWS2:Q", scale=alt.Scale(domain=[0, max(9, int(trend.NEWS2.max()))]))), width="stretch")
        for v in visits:
            if v["notes"]:
                with st.expander(f"Notes, {v['created']:%Y-%m-%d %H:%M} ({v['kind']})"):
                    st.write(v["notes"])
    else:
        st.caption("No visits yet.")
    st.button("New consultation", on_click=go, args=("Consult",))


def admin_page():
    st.header("Admin")
    with st.form("new_doctor"):
        username, password = st.text_input("New doctor username"), st.text_input("Password (8 or more characters)", type="password")
        if st.form_submit_button("Add doctor"):
            try:
                store().add_user(username, password, "doctor", by=st.session_state.user["username"])
                st.success("Doctor account created.")
            except ValueError as error:
                st.error(str(error))
    st.subheader("Accounts")
    st.dataframe(pd.DataFrame(store().users()))
    st.subheader("Audit log (latest 500)")
    st.dataframe(pd.DataFrame(store().audit_rows()))
