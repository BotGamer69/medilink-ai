from datetime import datetime, timedelta

import pytest

for module in ("sqlalchemy", "bcrypt", "cryptography"):
    pytest.importorskip(module)
from cryptography.fernet import Fernet, InvalidToken  # noqa: E402
from sqlalchemy import text  # noqa: E402

from store import DENIED, LOGIN, Store  # noqa: E402

T0 = datetime(2026, 1, 1, 9, 0)
PASSWORD = "correct horse"


@pytest.fixture
def store(tmp_path):
    s = Store(f"sqlite:///{tmp_path / 'clinic.db'}", Fernet.generate_key().decode())
    s.add_user("Dr.Ali", PASSWORD, "doctor")
    return s


def attempts(store, n, password="wrong", start=T0):
    return [store.login("dr.ali", password, start + timedelta(seconds=i))[0] for i in range(n)]


def test_account_locks_after_five_wrong_passwords_and_opens_after_five_minutes(store):
    assert attempts(store, LOGIN["max_failed"]) == [None] * LOGIN["max_failed"]
    assert store.login("dr.ali", PASSWORD, T0 + timedelta(minutes=1)) == (None, DENIED)  # locked: right password too
    opened = T0 + timedelta(minutes=LOGIN["lock_minutes"], seconds=10)
    user, _ = store.login("dr.ali", PASSWORD, opened)
    assert user["role"] == "doctor" and user["username"] == "dr.ali"


def test_four_wrong_passwords_do_not_lock_and_success_resets_the_count(store):
    attempts(store, LOGIN["max_failed"] - 1)
    assert store.login("dr.ali", PASSWORD, T0 + timedelta(seconds=10))[0]
    attempts(store, LOGIN["max_failed"] - 1, start=T0 + timedelta(seconds=20))
    assert store.login("dr.ali", PASSWORD, T0 + timedelta(seconds=40))[0]


def test_unknown_user_gets_the_same_message_as_a_wrong_password(store):
    assert store.login("nobody", "whatever1", T0) == store.login("dr.ali", "wrong", T0) == (None, DENIED)


@pytest.mark.parametrize("username,password,role", [("", PASSWORD, "doctor"), ("x", "short", "doctor"),
                                                    ("x", "a" * 73, "doctor"), ("x", PASSWORD, "owner"),
                                                    ("dr.ali", PASSWORD, "doctor")])
def test_add_user_rejects_bad_input_and_duplicates(store, username, password, role):
    with pytest.raises(ValueError):
        store.add_user(username, password, role)


def test_first_run_creates_the_admin_only_when_there_are_no_accounts(tmp_path):
    s = Store(f"sqlite:///{tmp_path / 'new.db'}", Fernet.generate_key().decode())
    s.ensure_admin("boss", "admin-pass-123")
    s.ensure_admin("second", "another-pass-123")
    assert [u["username"] for u in s.users()] == ["boss"] and s.users()[0]["role"] == "admin"
    s.ensure_admin(None, None)


def test_names_phones_and_notes_are_encrypted_at_rest_and_round_trip(store):
    user, _ = store.login("dr.ali", PASSWORD)
    pid = store.add_patient(user, "Ayesha Khan", "0300-1234567", 34, "female", False)
    store.add_visit(user, pid, "consult", {"triage": "ROUTINE"}, "1.0.0", notes="chest pain since monday")
    with store.engine.connect() as c:
        stored = " ".join(str(x) for row in c.execute(text("select name_enc, phone_enc from patients")) for x in row)
        stored += " " + str(c.execute(text("select notes_enc from visits")).scalar())
    assert not any(secret in stored for secret in ("Ayesha", "0300", "chest pain"))
    assert store.patient(pid)["name"] == "Ayesha Khan" and store.patient(pid)["phone"] == "0300-1234567"
    assert store.visits(pid)[0]["notes"] == "chest pain since monday"


def test_another_key_cannot_read_the_data(store):
    user, _ = store.login("dr.ali", PASSWORD)
    store.add_patient(user, "Ayesha Khan", "0300", 34, "female", None)
    other = Store(str(store.engine.url), Fernet.generate_key().decode())
    with pytest.raises(InvalidToken):
        other.patients()


def test_a_visit_is_saved_and_loaded_with_model_version_and_the_doctors_decision(store):
    user, _ = store.login("dr.ali", PASSWORD)
    pid = store.add_patient(user, "Bilal", "", 50, "male", None)
    store.add_visit(user, pid, "consult", {"top3": [{"disease": "Dengue", "p": 0.6}], "news2_total": 3}, "1.0.0",
                    diagnosis="Dengue", in_top3=True)
    store.add_visit(user, pid, "screening", {"values": {"systolic_bp": 150}}, "1.0.0")
    first, second = store.visits(pid)
    assert (first["kind"], first["model_version"], first["diagnosis"], first["in_top3"]) == ("consult", "1.0.0", "Dengue", True)
    assert first["data"]["news2_total"] == 3 and second["kind"] == "screening" and second["diagnosis"] is None


def test_search_finds_patients_by_name_or_phone(store):
    user, _ = store.login("dr.ali", PASSWORD)
    store.add_patient(user, "Ayesha Khan", "0300-1", 34, "female", None)
    store.add_patient(user, "Bilal Raza", "0333-2", 50, "male", None)
    assert [p["name"] for p in store.patients("ayesha")] == ["Ayesha Khan"]
    assert [p["name"] for p in store.patients("0333")] == ["Bilal Raza"]
    assert len(store.patients("")) == 2 and store.patients("zzz") == []


def test_audit_records_who_did_what_without_patient_details(store):
    attempts(store, 1)
    user, _ = store.login("dr.ali", PASSWORD, T0 + timedelta(seconds=5))
    pid = store.add_patient(user, "Ayesha Khan", "0300", 34, "female", None)
    store.add_visit(user, pid, "consult", {}, "1.0.0")
    store.log("dr.ali", "logout")
    rows = store.audit_rows()
    assert [r["action"] for r in reversed(rows)] == ["user_create", "failed_login", "login", "patient_create", "visit_save", "logout"]
    assert all(r["user"] for r in rows) and not any("Ayesha" in r["detail"] or "0300" in r["detail"] for r in rows)
