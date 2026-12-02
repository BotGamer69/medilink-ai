"""MediLink AI demonstration: decision support for clinicians on synthetic data. Run with: streamlit run app.py"""
import json
from datetime import date, timedelta
from functools import lru_cache

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ai.config import CFG, ROOT
from ai.conformal import case_result
from ai.infer_numpy import load_model, predict_proba
from ai.population.ears import METHODS, signals
from ai.population.priors import shift_prior
from ai.population.simulator import LABEL, simulate
from ai.reasoning import chronic, csp, meds
from ai.reasoning.info_gain import SYMPTOMS, app_step, consult_view
from ai.reasoning.news2 import news2
from ai.reasoning.records import summarise
from ai.reasoning.symptom_parser import parse
from ai.reasoning.triage import triage
from clinic import YES_NO, admin_page, login_screen, logout, patients_page, require_patient, save_visit, store

BANNER = "Decision support for clinicians, not a diagnosis. Demo deployment: do not enter real patient data."
ALPHA, E = CFG["conformal"]["alpha"], CFG["ears"]
VITALS = ("respiration_rate", "spo2", "systolic_bp", "diastolic_bp", "pulse", "temperature", "glucose")
START_DAY = date(2026, 1, 1)  # simulated day 0


@lru_cache
def resources():
    model = load_model(ROOT / "artifacts" / "model.json")
    conf = json.loads((ROOT / "artifacts" / "conformal.json").read_text(encoding="utf-8"))
    return model, conf, {s: i for i, s in enumerate(model["symptoms"])}


def start_case(text: str, temperature: float | None = None):
    """Three-state symptom vector and the triage-only facts from free text."""
    parsed = parse(text, temperature)
    index = resources()[2]
    x = np.zeros(len(index))
    x[[index[s] for s in parsed["present"]]] = 1
    x[[index[s] for s in parsed["absent"]]] = -1
    return x, set(parsed["triage_present"]), parsed


def vitals_assessment(v: dict, age, pregnant):
    """NEWS2 and the chronic screening facts from whatever vitals were entered."""
    scored = {k: v.get(k) for k in ("respiration_rate", "spo2", "systolic_bp", "pulse", "consciousness", "temperature")}
    scored["on_oxygen"] = v.get("on_oxygen") if v.get("spo2") is not None else None
    news = news2(scored, age=age, pregnant=pregnant) if any(x is not None for x in scored.values()) else None
    visit = {"systolic_bp": v.get("systolic_bp"), "diastolic_bp": v.get("diastolic_bp"), "random_glucose": v.get("glucose")}
    screen = chronic.screen([visit], age, pregnant) if any(x is not None for x in visit.values()) else None
    return news, screen, set(news["facts"] if news else ()) | set(screen["facts"] if screen else ())


def assess(case: dict, alpha: float = ALPHA) -> dict:
    """Probabilities, triage, conformal decision and the next step for the case so far. "No" answers are shown and
    used by the rules, but the model sees them as unknown (this scored better after engine-chosen questions)."""
    model, conf, index = resources()
    x = case["x"]
    seen, lik = consult_view(x, case["skipped"])
    p = predict_proba(model, seen[None])[0]
    tri = triage(case["facts"] | {s for s, i in index.items() if x[i] == 1})
    return {"p": p, "triage": tri, "case": case_result(p, seen, conf, alpha),
            "step": app_step(p, seen, conf, case["asked"], tri["level"], alpha, lik)}


def answer(symptom: int, value: int):
    case = st.session_state.case
    if value:
        case["x"][symptom] = value
    else:
        case["skipped"].append(symptom)
    case["asked"] += 1


def alert_days(counts: np.ndarray, method: str, setting: str) -> np.ndarray:
    """Boolean (districts, diseases, days): EARS alert days after the warm-up."""
    flags = signals(METHODS[method](counts), E[setting][method])
    flags[..., :E["warmup"]] = False
    return flags


def active_shifts(sim: dict, flags: np.ndarray, district: int, today: int) -> list:
    """Prior shifts in force on a simulated day, each with reason and expiry."""
    name, classes = f"District {district + 1}", resources()[0]["classes"]
    alerts = [{"disease": d, "district": name, "raised": START_DAY + timedelta(days=int(t)), "method": "EARS"}
              for k, d in enumerate(sim["diseases"]) for t in np.flatnonzero(flags[district, k, :today + 1])]
    return shift_prior(np.full(len(classes), 1 / len(classes)), classes, alerts, name, START_DAY + timedelta(days=today))["shifts"]


def show_triage(tri: dict):
    if tri["level"] == "EMERGENCY":
        st.error("EMERGENCY: act now and refer. Triage overrides the disease list below.")
    elif tri["level"] == "URGENT":
        st.warning("URGENT: same day clinical assessment. Triage overrides the disease list below.")
    else:
        st.success("No red flag rule fired.")
    for w in tri["warnings"]:
        st.warning(w)
    if tri["proof"]:
        with st.expander("Why (rules fired)"):
            st.table(pd.DataFrame([{"rule": s["rule"], "because": ", ".join(s["because"]), "level": s["level"],
                                    "source": s["source"]} for s in tri["proof"]]))


def show_diseases(r: dict):
    classes = resources()[0]["classes"]
    top = np.argsort(-r["p"])[:3]
    st.table(pd.DataFrame({"disease": [classes[i] for i in top], "probability": [f"{r['p'][i]:.1%}" for i in top]}))
    case = r["case"]
    if case["status"] == "refer":
        st.error("Refer: the model is not sure enough (empty conformal set).")
    elif case["status"] == "set":
        st.write(f"Conformal set (nominal {1 - ALPHA:.0%}): " + ", ".join(classes[i] for i in case["diseases"]))
        st.caption("Measured coverage after engine-chosen questions was about 77% on validation, below the nominal level.")
    if case.get("low_evidence"):
        st.warning("Low evidence: too few symptoms are present, so this set is not 90% reliable. Keep asking questions.")


def show_news(news):
    if news:
        st.metric("NEWS2 total", "not valid" if news["total"] is None else news["total"], news["risk"])
        st.caption(f"{news['response']}. Missing readings: {', '.join(news['missing']) or 'none'}")


def treatment(r: dict, news, patient: dict):
    case = r["case"]
    names = [resources()[0]["classes"][i] for i in case["diseases"]]
    if not names:
        return
    chosen = st.multiselect("Treatment options for", names, default=names[:1])
    res = csp.solve(chosen, patient, r["triage"]["level"], news["risk"] if news else None)
    if res["refer"]:
        st.error(res["reason"] or "Refer")
    else:
        st.table(pd.DataFrame({"slot": list(res["plan"]), "option": list(res["plan"].values())}))
    for slot, note in res.get("confirm", {}).items():
        st.warning(f"{slot}: {note}")
    if res["eliminated"]:
        with st.expander("Options removed and why"):
            st.table(pd.DataFrame(res["eliminated"])[["slot", "option", "constraint"]])


def show_medication(out: dict):
    if out["daily"]:
        st.table(pd.DataFrame(out["daily"])[["ingredient", "total_mg", "max_mg", "status", "source"]])
    for key, label in (("allergies", "Allergy"), ("interactions", "Interaction"), ("duplicates", "Duplicate ingredient"),
                       ("unrecognised", "Not recognised")):
        for item in out[key]:
            st.warning(f"{label}: {item}")


def medication_check(allergies: list):
    text = st.text_area("Medication check: prescription, one medicine per line", placeholder="Panadol 500mg 1 tablet TDS")
    if text.strip():
        show_medication(meds.check(text, allergies))


def records():
    st.header("Patient records")
    patient = require_patient()
    if patient is None:
        return
    st.caption(f"Patient: {patient['name']}")
    text = st.text_area("Paste the patient record", height=220, placeholder="45 year old male. BP 150/95, pulse 88 ...")
    if not text.strip():
        return
    out = summarise(text)
    st.subheader("Key facts")
    st.table(pd.DataFrame({"item": list(out["facts"]), "value": list(out["facts"].values())}))
    sym = out["symptoms"]
    present, absent = sym["present"] + sym["triage_present"], sym["absent"] + sym["triage_absent"]
    st.write("Present: " + (", ".join(s.replace("_", " ") for s in present) or "none"))
    st.write("Said no: " + (", ".join(s.replace("_", " ") for s in absent) or "none"))
    for item in out["missing"]:
        st.warning(f"Not in the record: {item}")
    if out["medicines"]:
        st.subheader("Medication check")
        show_medication(out["medicines"])
    if st.button("Save to patient record"):
        save_visit("record", {"facts": out["facts"], "missing": out["missing"], "present": present, "absent": absent},
                   resources()[0]["version"], notes=text)


def decision_block(r: dict, case: dict, present: list, absent: list):
    classes = resources()[0]["classes"]
    top = np.argsort(-r["p"])[:3]
    names = [classes[i] for i in top]
    st.subheader("Doctor's final decision")
    choice = st.radio("Decision", [*(f"Agree: {n}" for n in names), "Other diagnosis"])
    other = st.text_input("Other diagnosis") if choice == "Other diagnosis" else ""
    diagnosis = other.strip() if choice == "Other diagnosis" else choice.removeprefix("Agree: ")
    notes = st.text_area("Notes (stored encrypted)")
    if case.get("saved"):
        st.success("Visit saved.")
    elif st.button("Save visit", disabled=not diagnosis):
        news = case["news"]
        data = {"present": present, "absent": absent, "triage": r["triage"]["level"], "vitals": case["vitals"],
                "top3": [{"disease": classes[i], "p": round(float(r["p"][i]), 4)} for i in top],
                "set": [classes[i] for i in r["case"]["diseases"]], "status": r["case"]["status"],
                "low_evidence": r["case"].get("low_evidence", False), "questions": case["asked"],
                "news2_total": news["total"] if news else None, "news2_risk": news["risk"] if news else None}
        save_visit("consult", data, resources()[0]["version"], notes, diagnosis, diagnosis in names)
        case["saved"] = True


def consult():
    st.header("Consult")
    patient = require_patient()
    if patient is None:
        return
    st.caption(f"Patient: {patient['name']}")
    sexes, pid = ["unknown", "female", "male"], patient["id"]
    with st.form("intake"):
        text = st.text_area("Symptoms (English or Roman Urdu)", placeholder="bukhar aur sir dard hai, khansi nahi")
        a, b, c = st.columns(3)
        age = a.number_input("Age", 0, 120, value=patient["age"], key=f"age{pid}")
        sex = b.selectbox("Sex", sexes, index=sexes.index(patient["sex"] or "unknown"), key=f"sex{pid}")
        pregnant = c.selectbox("Pregnant", list(YES_NO), index=list(YES_NO.values()).index(patient["pregnant"]),
                               key=f"pregnant{pid}")
        with st.expander("Optional vitals"):
            cols = st.columns(4)
            v = {k: cols[i % 4].number_input(k.replace("_", " "), value=None) for i, k in enumerate(VITALS)}
            v["on_oxygen"] = st.checkbox("On oxygen")
            v["consciousness"] = st.selectbox("Consciousness", [None, "A", "C", "V", "P", "U"],
                                              format_func=lambda s: "not recorded" if s is None else s)
        if st.form_submit_button("Start consultation"):
            preg = YES_NO[pregnant]
            news, _, facts = vitals_assessment(v, age, preg)
            x, extra, parsed = start_case(text, v["temperature"])
            st.session_state.case = {"x": x, "facts": extra | facts, "asked": 0, "skipped": [], "news": news,
                                     "vitals": {k: val for k, val in v.items() if val}, "ambiguous": parsed["ambiguous"],
                                     "patient": {"age": age, "sex": None if sex == "unknown" else sex, "pregnant": preg}}
    case = st.session_state.get("case")
    if case is None:
        return
    r = assess(case)
    show_triage(r["triage"])
    step = r["step"]
    present = [SYMPTOMS[i] for i in np.flatnonzero(case["x"] == 1)]
    absent = [SYMPTOMS[i] for i in np.flatnonzero(case["x"] == -1)]
    st.caption(f"Present: {', '.join(s.replace('_', ' ') for s in present) or 'none'}. "
               f"Said no: {', '.join(s.replace('_', ' ') for s in absent) or 'none'}.")
    if case["ambiguous"]:
        st.info(case["ambiguous"]["question"])
    if step["status"] == "need_main_complaint":
        st.info(step["prompt"])
        return
    if step["status"] == "ask":
        q = step["symptom"]
        st.subheader(f"Does the patient have {SYMPTOMS[q].replace('_', ' ')}?")
        for col, (label, value) in zip(st.columns(3), (("Yes", 1), ("No", -1), ("Don't know", 0))):
            col.button(label, on_click=answer, args=(q, value), width="stretch", key=f"{label}{case['asked']}")
    else:
        st.info(f"Questions finished: {step['reason'].replace('_', ' ')}.")
    show_diseases(r)
    show_news(case["news"])
    decision_block(r, case, present, absent)
    st.subheader("Treatment options")
    d = st.columns(3)
    allergies = [s for s in st.text_input("Allergies (comma separated)").split(",") if s.strip()]
    patient = {**case["patient"], "weight": d[0].number_input("Weight (kg)", 0.0, 300.0, value=None),
               "allergies": allergies, "symptoms": present,
               "pregnancy_week": d[1].number_input("Pregnancy week", 0, 42, value=None),
               "current_medicines": [s for s in d[2].text_input("Current medicines (comma separated)").split(",") if s.strip()]}
    treatment(r, case["news"], patient)
    medication_check(allergies)


def screening():
    st.header("Chronic screening")
    patient = require_patient()
    if patient is None:
        return
    st.caption(f"Patient: {patient['name']}")
    age, pregnant, pid = patient["age"], patient["pregnant"], patient["id"]
    cols = st.columns(5)
    visit = {k: cols[i].number_input(label, value=None, key=f"{k}{pid}") for i, (k, label) in enumerate((
        ("systolic_bp", "Systolic BP"), ("diastolic_bp", "Diastolic BP"), ("fasting_glucose", "Fasting glucose mg/dL"),
        ("random_glucose", "Random glucose mg/dL"), ("hba1c", "HbA1c %")))}
    out = chronic.screen([visit], age, pregnant) if any(x is not None for x in visit.values()) else None
    if out:
        st.table(pd.DataFrame([{"test": k, "category": r["category"], "screen": r["screen"], "note": r["note"]}
                               for k, r in out["results"].items()]))
        for w in out["warnings"]:
            st.warning(w)
    st.subheader("Diabetes or prediabetes risk (screening only)")
    with st.form("risk"):
        flags = ("HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                 "HvyAlcoholConsump", "DiffWalk")
        cols = st.columns(5)
        answers = {f: int(cols[i % 5].checkbox(f)) for i, f in enumerate(flags)}
        answers["BMI"] = st.number_input("BMI", 10.0, 70.0, value=None)
        answers["GenHlth"] = st.slider("General health (1 excellent, 5 poor)", 1, 5, 3)
        answers["Sex"] = int(patient["sex"] == "male")
        if st.form_submit_button("Screen"):
            st.session_state[f"risk{pid}"] = chronic.diabetes_risk(answers, age, pregnant)
    risk = st.session_state.get(f"risk{pid}")
    if risk:
        st.write(f"**{risk['screen']}**" + (f" (estimated risk {risk['risk']:.0%})" if risk["risk"] is not None else ""))
        if risk["missing"]:
            st.caption("Missing: " + ", ".join(risk["missing"]))
        st.caption("Trained on US survey data (BRFSS 2015); the label is self-reported diabetes or prediabetes. "
                   "A positive screen means confirm with a test, not a diagnosis.")
    if (out or risk) and st.button("Save to patient record"):
        data = {"values": {k: x for k, x in visit.items() if x is not None},
                "categories": {k: r["category"] for k, r in out["results"].items()} if out else {},
                "triage": triage(set(out["facts"]))["level"] if out else "ROUTINE",
                "risk": {k: risk[k] for k in ("name", "version", "risk", "screen")} if risk else None}
        save_visit("screening", data, resources()[0]["version"])


def hub():
    st.header("Outbreak hub")
    st.warning(LABEL)
    a, b, c, d = st.columns(4)
    sim = simulate(a.selectbox("Simulated seed", E["test_seeds"]))
    district = b.selectbox("District", range(CFG["simulator"]["districts"]), format_func=lambda i: f"District {i + 1}")
    k = c.selectbox("Disease", range(len(sim["diseases"])), format_func=lambda i: sim["diseases"][i])
    method = d.radio("Method", list(METHODS), horizontal=True)
    setting = st.radio("Thresholds", ["tuned", "default"], format_func=lambda s: f"{s} {E[s][method]}", horizontal=True)
    flags = alert_days(sim["counts"], method, setting)
    series = pd.DataFrame({"day": np.arange(sim["counts"].shape[-1]), "count": sim["counts"][district, k],
                           "alert": flags[district, k]})
    line = alt.Chart(series).mark_line().encode(x="day", y="count")
    st.altair_chart(line + alt.Chart(series[series.alert]).mark_point(color="red", size=80).encode(x="day", y="count"),
                    width="stretch")
    st.caption("Red points are alert days (simulated counts).")
    truth = [o for o in sim["outbreaks"] if o["district"] == district and o["disease"] == sim["diseases"][k]]
    st.write("Injected outbreaks in this series (simulation truth): " +
             (", ".join(f"days {o['start']} to {o['end']}" for o in truth) or "none"))
    today = st.slider("Simulated day", 0, series.day.max(), int(series.day.max()))
    shifts = active_shifts(sim, flags, district, today)
    st.subheader(f"Active prior shifts in District {district + 1}, simulated day {today}")
    if shifts:
        st.table(pd.DataFrame(shifts)[["disease", "factor", "raised", "expires", "reason"]])
    else:
        st.caption("None.")


def evaluation():
    st.header("Model and evaluation")
    model = resources()[0]
    st.caption(f"Live model version {model['version']}, temperature {model['temperature']:.3f}")
    card, figures = ROOT / "artifacts" / "model_card.md", sorted((ROOT / "eval" / "figures").glob("*.png"))
    if not card.exists() and not figures:
        st.info("Evaluation running: figures and the model card appear when it finishes.")
    if card.exists():
        st.markdown(card.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "eval").glob("*.csv")):
        with st.expander(path.stem):
            st.dataframe(pd.read_csv(path))
    for path in figures:
        st.image(str(path), caption=path.stem)


DOCTOR_PAGES = {"Patients": patients_page, "Consult": consult, "Chronic screening": screening,
                "Patient records": records, "Outbreak hub": hub}
ADMIN_PAGES = {"About the AI": evaluation, "Admin": admin_page}
PAGES = DOCTOR_PAGES | ADMIN_PAGES


def main():
    st.set_page_config(page_title="MediLink AI", layout="centered")
    st.warning(BANNER)
    try:
        store()
    except RuntimeError as error:
        st.error(str(error))
        return
    user = st.session_state.get("user")
    if user is None:
        login_screen()
        return
    pages = DOCTOR_PAGES | (ADMIN_PAGES if user["role"] == "admin" else {})
    if st.session_state.get("page") not in pages:
        st.session_state.page = "Patients"
    st.sidebar.write(f"Signed in as {user['username']} ({user['role']})")
    st.sidebar.button("Log out", on_click=logout)
    st.sidebar.radio("Page", list(pages), key="page")
    pages[st.session_state.page]()


if __name__ == "__main__":
    main()
