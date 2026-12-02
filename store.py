"""Clinic storage: tables, field encryption, password login with lockout, and the audit log.
SQLite file locally; Postgres when DATABASE_URL is set. Names, phone numbers and free text are stored encrypted."""
import json
import os
from datetime import datetime, timedelta, timezone

import bcrypt
from cryptography.fernet import Fernet
from sqlalchemy import ForeignKey, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from ai.config import CFG, ROOT

LOGIN = CFG["login"]
ROLES = ("doctor", "admin")
DUMMY_HASH = bcrypt.hashpw(b"dummy", bcrypt.gensalt()).decode()  # unknown users cost the same time as known ones
DENIED = "Wrong username or password, or the account is locked for a few minutes."


def get_secret(name: str) -> str | None:
    """Streamlit secrets first (online), then environment variables, then the local .env file."""
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file locally, or not running under streamlit
        pass
    if name in os.environ:
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip().strip("\"'")
    return None


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC works the same on SQLite and Postgres


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(10))
    failed: Mapped[int] = mapped_column(default=0)
    locked_until: Mapped[datetime | None]
    created: Mapped[datetime] = mapped_column(default=utcnow)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    name_enc: Mapped[str] = mapped_column(Text)
    phone_enc: Mapped[str | None] = mapped_column(Text)
    age: Mapped[int | None]
    sex: Mapped[str | None] = mapped_column(String(10))
    pregnant: Mapped[bool | None]
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created: Mapped[datetime] = mapped_column(default=utcnow)


class Visit(Base):
    __tablename__ = "visits"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created: Mapped[datetime] = mapped_column(default=utcnow)
    kind: Mapped[str] = mapped_column(String(20))
    model_version: Mapped[str] = mapped_column(String(20))
    data: Mapped[str] = mapped_column(Text)  # JSON of measurements and model output, no names or free text
    notes_enc: Mapped[str | None] = mapped_column(Text)
    diagnosis: Mapped[str | None] = mapped_column(String(120))
    in_top3: Mapped[bool | None]


class Audit(Base):
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(primary_key=True)
    time: Mapped[datetime]
    username: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(40))
    detail: Mapped[str] = mapped_column(String(200), default="")  # ids only, never patient details


class Store:
    def __init__(self, url: str | None = None, key: str | None = None):
        url = url or get_secret("DATABASE_URL") or f"sqlite:///{ROOT / 'medilink.db'}"
        self.engine = create_engine(url.replace("postgres://", "postgresql://", 1), pool_pre_ping=True)
        key = key or get_secret("FERNET_KEY")
        if not key:
            raise RuntimeError("FERNET_KEY is not set: patient data cannot be stored without encryption")
        self.fernet = Fernet(key)
        Base.metadata.create_all(self.engine)

    def seal(self, text: str | None) -> str | None:
        return self.fernet.encrypt(text.encode()).decode() if text else None

    def unseal(self, token: str | None) -> str:
        return self.fernet.decrypt(token.encode()).decode() if token else ""

    def _audit(self, s: Session, username: str, action: str, detail: str = "", at: datetime | None = None):
        s.add(Audit(time=at or utcnow(), username=username, action=action, detail=detail))

    def log(self, username: str, action: str, detail: str = ""):
        with Session(self.engine) as s, s.begin():
            self._audit(s, username, action, detail)

    def has_users(self) -> bool:
        with Session(self.engine) as s:
            return s.scalar(select(User.id).limit(1)) is not None

    def add_user(self, username: str, password: str, role: str = "doctor", by: str = "system"):
        username = username.strip().lower()
        if not username or len(password) < 8 or len(password.encode()) > 72 or role not in ROLES:
            raise ValueError("username needed, password 8 to 72 characters, role doctor or admin")
        with Session(self.engine) as s, s.begin():
            if s.scalar(select(User).where(User.username == username)):
                raise ValueError("username already taken")
            s.add(User(username=username, role=role, locked_until=None,
                       password_hash=bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()))
            self._audit(s, by, "user_create", f"{username} ({role})")

    def ensure_admin(self, username: str | None, password: str | None):
        """First run: create the admin from the secrets when there are no accounts yet."""
        if username and password and not self.has_users():
            self.add_user(username, password, "admin")

    def login(self, username: str, password: str, at: datetime | None = None):
        """(user, message). After max_failed wrong passwords the account is locked for lock_minutes; a locked
        account refuses even the right password. The message never says whether the username exists."""
        at, username = at or utcnow(), username.strip().lower()
        with Session(self.engine) as s, s.begin():
            user = s.scalar(select(User).where(User.username == username))
            if user and user.locked_until and user.locked_until > at:
                self._audit(s, username, "login_refused_locked", at=at)
                return None, DENIED
            hashed = user.password_hash if user else DUMMY_HASH
            if bcrypt.checkpw(password.encode()[:72], hashed.encode()) and user:
                user.failed, user.locked_until = 0, None
                self._audit(s, username, "login", at=at)
                return {"id": user.id, "username": user.username, "role": user.role}, ""
            if user:
                user.failed += 1
                if user.failed >= LOGIN["max_failed"]:
                    user.failed, user.locked_until = 0, at + timedelta(minutes=LOGIN["lock_minutes"])
                    self._audit(s, username, "account_locked", at=at)
            self._audit(s, username, "failed_login", at=at)
            return None, DENIED

    def add_patient(self, user: dict, name: str, phone: str, age, sex, pregnant) -> int:
        with Session(self.engine) as s, s.begin():
            p = Patient(name_enc=self.seal(name.strip()), phone_enc=self.seal(phone.strip()), age=age, sex=sex,
                        pregnant=pregnant, created_by=user["id"])
            s.add(p)
            s.flush()
            self._audit(s, user["username"], "patient_create", f"patient {p.id}")
            return p.id

    def _patient(self, p: Patient) -> dict:
        return {"id": p.id, "name": self.unseal(p.name_enc), "phone": self.unseal(p.phone_enc), "age": p.age,
                "sex": p.sex, "pregnant": p.pregnant}

    def patients(self, query: str = "") -> list[dict]:
        """Newest first. Names are encrypted, so the search decrypts and filters here (fine for one clinic)."""
        with Session(self.engine) as s:
            rows = [self._patient(p) for p in s.scalars(select(Patient).order_by(Patient.id.desc()))]
        q = query.strip().lower()
        return [r for r in rows if q in r["name"].lower() or q in r["phone"]] if q else rows

    def patient(self, patient_id: int) -> dict:
        with Session(self.engine) as s:
            return self._patient(s.get(Patient, patient_id))

    def add_visit(self, user: dict, patient_id: int, kind: str, data: dict, model_version: str, notes: str = "",
                  diagnosis: str | None = None, in_top3: bool | None = None) -> int:
        with Session(self.engine) as s, s.begin():
            v = Visit(patient_id=patient_id, user_id=user["id"], kind=kind, model_version=model_version,
                      data=json.dumps(data, default=str), notes_enc=self.seal(notes), diagnosis=diagnosis,
                      in_top3=in_top3)
            s.add(v)
            s.flush()
            self._audit(s, user["username"], "visit_save", f"patient {patient_id} visit {v.id} {kind}")
            return v.id

    def visits(self, patient_id: int) -> list[dict]:
        """Oldest first."""
        with Session(self.engine) as s:
            rows = s.scalars(select(Visit).where(Visit.patient_id == patient_id).order_by(Visit.id)).all()
            return [{"id": v.id, "created": v.created, "kind": v.kind, "model_version": v.model_version,
                     "data": json.loads(v.data), "notes": self.unseal(v.notes_enc), "diagnosis": v.diagnosis,
                     "in_top3": v.in_top3} for v in rows]

    def users(self) -> list[dict]:
        with Session(self.engine) as s:
            return [{"username": u.username, "role": u.role, "locked_until": u.locked_until, "created": u.created}
                    for u in s.scalars(select(User).order_by(User.id))]

    def audit_rows(self, limit: int = 500) -> list[dict]:
        with Session(self.engine) as s:
            return [{"time": a.time, "user": a.username, "action": a.action, "detail": a.detail}
                    for a in s.scalars(select(Audit).order_by(Audit.id.desc()).limit(limit))]
