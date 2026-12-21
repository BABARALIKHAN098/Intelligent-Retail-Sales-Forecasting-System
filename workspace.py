"""RetailIQ account, access and policy boundaries."""
import hashlib
import os
import secrets
import smtplib
import ssl
import time
from email.message import EmailMessage

import pyotp
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from cryptography.fernet import Fernet
from fastapi import BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, delete, update


from workspace_db import (accounts, sessions, events, tickets, links, documents,
                          limits, database, uid)

hasher = PasswordHasher()
dummy = hasher.hash(secrets.token_hex(32))
roles = ("planner", "analyst", "administrator")
required = {"Terms of Use", "Acceptable Use"}
notice = "Privacy Notice"
purposes = "Usage analytics"
kinds = ("Access", "Correction", "Export", "Deletion", "Objection", "Other")
cookie = "retail_session"


def now():
    return int(time.time())


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def check(condition, status=403, message="Access denied. Contact your administrator."):
    if not condition:
        raise HTTPException(status, message)


def verify_password(password, encoded):
    try:
        return hasher.verify(encoded or dummy, password)
    except VerificationError:
        return False


def rows(db, query):
    return [dict(row) for row in db.execute(query).mappings()]


def send_link(email, token):
    msg = EmailMessage()
    msg["Subject"] = "RetailIQ account access"
    msg["From"] = os.environ["RETAIL_FROM"]
    msg["To"] = email
    msg.set_content("Set your password within 30 minutes at " +
                    os.environ["RETAIL_ORIGIN"] + "/#reset=" + token)
    with smtplib.SMTP_SSL(os.environ["RETAIL_SMTP"], 465, timeout=10,
                          context=ssl.create_default_context()) as server:
        server.login(os.environ["RETAIL_FROM"], os.environ["RETAIL_SMTP_PASSWORD"])
        server.send_message(msg)


def issue_link(db, account, tasks):
    token = secrets.token_urlsafe(32)
    db.execute(links.insert().values(subject=account.id, digest=digest(token), expires=now()+1800))
    tasks.add_task(send_link, account.email, token)


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=512)


class Reset(BaseModel):
    token: str
    password: str = Field(min_length=12, max_length=512)


class Assignment(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    role: str
    grants: list[tuple[str, str]]
    disabled: bool
    password: str = Field(max_length=512)


def install(api):
    engine = database()
    workspace = os.getenv("RETAIL_WORKSPACE", "RetailIQ")
    local = os.getenv("RETAIL_LOCAL") == "1"
    key = os.getenv("RETAIL_KEY")
    cipher = Fernet(key) if key else None
    optional = os.getenv("RETAIL_ANALYTICS") == "1"
    origin = os.getenv("RETAIL_ORIGIN")

    @api.middleware("http")
    async def protect(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and not probe(request):
            if (request.headers.get("x-retail") != "1" or
                    request.headers.get("origin") not in (None, origin or str(request.base_url).rstrip("/"))):
                return JSONResponse({"detail": "Invalid request origin"}, 403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})
        return response

    def check_release():
        if os.getenv("RETAIL_PRODUCTION") != "1":
            return
        check(not local and engine.dialect.name == "postgresql" and cipher and
              origin and origin.startswith("https://") and os.getenv("RETAIL_SUPPORT")
              and os.getenv("RETAIL_SMTP") and os.getenv("RETAIL_FROM") and
              os.getenv("RETAIL_SMTP_PASSWORD"), 503, "Workspace configuration incomplete.")
        with engine.connect() as db:
            names = {d["name"] for d in current(db) if d["version"] != "demo-1" and d["effective"]}
            check(required.union({notice}) <= names and db.scalar(select(accounts.c.id).where(
                  accounts.c.role == "administrator", accounts.c.disabled.is_(False))),
                  503, "Workspace provisioning incomplete.")

    api.state.check_release = check_release

    def connection():
        with engine.begin() as db:
            yield db

    def throttle(request, label, identity):
        for value, maximum in [(request.client.host, 40), (identity, 6)]:
            k = digest(label + value)
            with engine.begin() as db:
                db.execute(delete(limits).where(limits.c.expires <= now()))
                n = db.execute(update(limits).where(limits.c.id == k)
                               .values(hits=limits.c.hits+1).returning(limits.c.hits, limits.c.expires)).first()
                if not n:
                    db.execute(limits.insert().values(id=k, hits=1, expires=now()+300))
                elif n.hits > maximum:
                    seconds = max(1, n.expires-now())
                    raise HTTPException(429, f"Try again in {seconds} seconds.",
                                        headers={"Retry-After": str(seconds)})

    def record(db, user, action, target, once=None):
        db.execute(events.insert().values(subject=user.id, workspace=workspace, locale="en",
                   action=action, target=target, at=time.time_ns() // 1000, once=once))

    def current(db):
        return rows(db, select(documents).where(documents.c.current.is_(True)))

    def pending(db, user):
        accepted = set(db.scalars(select(events.c.target).where(
            events.c.subject == user.id, events.c.action == "agreement")))
        docs = current(db)
        return (not required.union({notice}) <= {d["name"] for d in docs} or
                any(d["name"] in required and d["id"] not in accepted for d in docs))

    def session(request: Request, db=Depends(connection)):
        s = db.execute(select(sessions).where(sessions.c.digest == digest(
            request.cookies.get(cookie, "")), sessions.c.expires > now())).first()
        check(s, 401, "Sign in to continue.")
        user = db.execute(select(accounts).where(accounts.c.id == s.subject,
                          accounts.c.disabled.is_(False))).first()
        check(user, 401, "Sign in to continue.")
        request.state.session = s
        return user

    def identity(request: Request, user=Depends(session)):
        check(request.state.session.stage == "verified", 401, "Verify your identity.")
        return user

    def authorized(user=Depends(identity), db=Depends(connection)):
        check(not pending(db, user), 403, "Review workspace policies.")
        return user

    def forecast(request: Request):
        if probe(request):
            return None
        with engine.begin() as db:
            return authorized(identity(request, session(request, db)), db)

    def probe(request):
        token = os.getenv("RETAIL_PROBE", "")
        return len(token) >= 32 and secrets.compare_digest(
            request.headers.get("x-probe", "").encode(), token.encode())

    def analyst(user=Depends(authorized)):
        check(user.role == "analyst")
        return user

    def admin(user=Depends(authorized)):
        check(user.role == "administrator")
        return user

    def rotate(db, response, user, stage, old=None, secret=None):
        if old:
            db.execute(delete(sessions).where(sessions.c.id == old.id))
        token = secrets.token_urlsafe(32)
        ttl = 1800 if stage == "verified" else 300
        db.execute(sessions.insert().values(subject=user.id, digest=digest(token),
            expires=now()+ttl, issued=now(), stage=stage, pending=secret))
        response.set_cookie(cookie, token, max_age=ttl, httponly=True, secure=not local,
                            samesite="strict", path="/")

    @api.post("/api/login")
    def login(data: Credentials, request: Request, response: Response):
        email = data.email.lower().strip()
        throttle(request, "login", email)
        with engine.begin() as db:
            user = db.execute(select(accounts).where(accounts.c.email == email).with_for_update()).first()
            valid = verify_password(data.password, user.password if user else None)
            check(valid and user and not user.disabled, 401,
                  "We couldn’t sign you in. Check your details or recover access.")
            challenge = user.role == "administrator" or user.factor or os.getenv("RETAIL_MFA") == "1"
            secret = None
            if challenge:
                check(cipher, 503, "Contact support to configure verification.")
                if not user.factor:
                    secret = cipher.encrypt(pyotp.random_base32().encode()).decode()
            rotate(db, response, user, "challenge" if challenge else "verified", secret=secret)
            return {"challenge": bool(challenge)}

    @api.post("/api/verify")
    def verify(request: Request, response: Response, data: dict[str, str]):
        with engine.begin() as db:
            user = session(request, db)
        throttle(request, "factor", user.id)
        with engine.begin() as db:
            user = session(request, db)
            s = request.state.session
            check(s.stage == "challenge" and cipher)
            secret = user.factor or s.pending
            otp = pyotp.TOTP(cipher.decrypt(secret.encode()).decode())
            step = now() // 30
            check(otp.verify(data.get("code", "")), 400, "Check your authenticator code.")
            check(db.execute(update(accounts).where(accounts.c.id == user.id,
                  accounts.c.last_step < step, accounts.c.factor == user.factor)
                  .values(factor=secret, last_step=step)).rowcount, 400, "Wait for a new code.")
            rotate(db, response, user, "verified", s)

    @api.post("/api/recover")
    def recover(data: dict[str, str], request: Request, tasks: BackgroundTasks, db=Depends(connection)):
        email = data.get("email", "").strip().lower()
        throttle(request, "recover", email)
        check(os.getenv("RETAIL_SMTP") and origin, 503, "Contact your administrator for recovery.")
        user = db.execute(select(accounts).where(accounts.c.email == email,
                          accounts.c.disabled.is_(False))).first()
        if user:
            issue_link(db, user, tasks)
        return {"message": "If eligible, you’ll receive an email with next steps."}

    @api.post("/api/reset")
    def reset(data: Reset, request: Request, db=Depends(connection)):
        throttle(request, "reset", digest(data.token))
        target = db.scalar(delete(links).where(links.c.digest == digest(data.token),
                           links.c.expires > now()).returning(links.c.subject))
        check(target, 400, "Request a new link.")
        db.execute(update(accounts).where(accounts.c.id == target).values(password=hasher.hash(data.password)))
        for table in (sessions, links):
            db.execute(delete(table).where(table.c.subject == target))

    @api.post("/api/logout")
    def logout(request: Request, response: Response, db=Depends(connection)):
        db.execute(delete(sessions).where(sessions.c.digest == digest(request.cookies.get(cookie, ""))))
        response.delete_cookie(cookie)

    @api.post("/api/extend")
    def extend(request: Request, response: Response, user=Depends(identity), db=Depends(connection)):
        rotate(db, response, user, "verified", request.state.session)

    @api.get("/api/documents")
    def public(db=Depends(connection)):
        return {"documents": current(db), "support": os.getenv("RETAIL_SUPPORT", "Your workspace administrator"),
                "analytics": optional, "workspace": workspace}

    @api.get("/api/me")
    def me(request: Request, user=Depends(session), db=Depends(connection)):
        s = request.state.session
        if s.stage != "verified":
            return {"stage": "challenge", "key": cipher.decrypt(s.pending.encode()).decode() if s.pending else None}
        history = rows(db, select(events.c.action, events.c.target, events.c.at)
                       .where(events.c.subject == user.id).order_by(events.c.at.desc(), events.c.id))
        for item in history:
            item["at"] /= 1_000_000
        return dict(stage="review" if pending(db, user) else "ready", email=user.email,
                    role=user.role, expires=s.expires, history=history, session=s.id,
                    sessions=rows(db, select(sessions.c.id, sessions.c.expires).where(
                        sessions.c.subject == user.id, sessions.c.expires > now())),
                    requests=rows(db, select(tickets).where(tickets.c.subject == user.id)),
                    versions=rows(db, select(documents.c.name, documents.c.version, documents.c.id)))

    @api.post("/api/revoke")
    def revoke(request: Request, user=Depends(identity), db=Depends(connection)):
        db.execute(delete(sessions).where(sessions.c.subject == user.id,
                                          sessions.c.id != request.state.session.id))


    @api.post("/api/policies")
    def policies(data: dict, request: Request, response: Response, user=Depends(identity), db=Depends(connection)):
        docs = rows(db, select(documents).where(documents.c.current.is_(True)).with_for_update())
        check({d["id"] for d in docs} == set(data.get("versions", [])), 409,
              "Policies changed. Review the current versions.")
        action = data.get("action")
        if action == "decline":
            for doc in docs:
                if doc["name"] in required:
                    record(db, user, "refusal", doc["id"])
            logout(request, response, db)
            return
        check(action in ("present", "agree", "preferences"), 422, "Unknown decision.")
        if action in ("present", "agree"):
            check(required.union({notice}) <= {d["name"] for d in docs}, 503, "Policies unavailable.")
            for doc in docs:
                key_id = user.id + doc["id"]
                if action == "present":
                    event = "presentation"
                elif doc["name"] in required:
                    event = "agreement"
                else:
                    continue
                once = event + key_id
                if not db.scalar(select(events.c.id).where(events.c.once == once)):
                    if event == "agreement":
                        check(doc["id"] in data.get("accepted", []), 422, "Complete required agreements.")
                    record(db, user, event, doc["id"], once)
        if optional and action in ("agree", "preferences"):
            choice = data.get("allow")
            check(isinstance(choice, bool), 422, "Choose a preference.")
            db.execute(select(accounts).where(accounts.c.id == user.id).with_for_update())
            last = db.scalar(select(events.c.action).where(events.c.subject == user.id,
                             events.c.target == purposes).order_by(events.c.at.desc()).limit(1))
            if (last == "allowed") != choice or last is None:
                record(db, user, "allowed" if choice else "withdrawal" if last else "refusal", purposes)

    @api.post("/api/requests")
    def submit(data: dict[str, str], user=Depends(identity), db=Depends(connection)):
        check(data.get("kind") in kinds, 422, "Select a request type.")
        ref = uid()
        db.execute(tickets.insert().values(id=ref, subject=user.id, kind=data["kind"],
                                           status="Submitted", at=now(), note=""))
        return {"reference": ref}

    @api.get("/api/admin")
    def management(user=Depends(admin), db=Depends(connection)):
        audit = rows(db, select(events.c.subject, events.c.action, events.c.target,
                     events.c.at).order_by(events.c.at.desc()).limit(100))
        for item in audit:
            item["at"] /= 1_000_000
        return dict(accounts=rows(db, select(accounts.c.email, accounts.c.role, accounts.c.disabled,
                                             accounts.c.grants, accounts.c.id)),
                    catalog=sorted(getattr(api.state.pipeline, "series", {})),
                    requests=rows(db, select(tickets)),
                    documents=rows(db, select(documents)),
                    audit=audit)

    def confirm(user, password, request):
        throttle(request, "confirm", user.id)
        check(verify_password(password, user.password), 400, "Check your password.")

    @api.post("/api/admin/access")
    def access(data: Assignment, request: Request, tasks: BackgroundTasks,
               user=Depends(admin), db=Depends(connection)):
        confirm(user, data.password, request)
        email = data.email.lower()
        check(email != user.email and data.role in roles)
        check(all(pair in getattr(api.state.pipeline, "series", {}) for pair in data.grants))
        target = db.execute(select(accounts).where(accounts.c.email == email).with_for_update()).first()
        attrs = dict(role=data.role, grants=data.grants, disabled=data.disabled)
        if target:
            db.execute(update(accounts).where(accounts.c.id == target.id).values(**attrs))
            for table in (sessions, links):
                db.execute(delete(table).where(table.c.subject == target.id))
        else:
            check(os.getenv("RETAIL_SMTP") and origin, 503, "Configure invitation delivery first.")
            target = db.execute(accounts.insert().values(email=email, **attrs)
                                .returning(accounts.c.id, accounts.c.email)).first()
            issue_link(db, target, tasks)
        record(db, user, "access updated", target.id)

    @api.post("/api/admin/request")
    def resolve(data: dict[str, str], request: Request, user=Depends(admin), db=Depends(connection)):
        confirm(user, data.get("password", ""), request)
        check(data.get("status") in ("In review", "Completed", "Declined") and data.get("note"), 422)
        check(db.execute(update(tickets).where(tickets.c.id == data.get("id"))
              .values(status=data["status"], note=data["note"])).rowcount, 404)
        record(db, user, "request updated", data["id"])

    @api.post("/api/admin/document")
    def publish(data: dict[str, str], request: Request, user=Depends(admin), db=Depends(connection)):
        confirm(user, data.get("password", ""), request)
        name = data.get("name")
        check(name in required.union({notice}) and all(data.get(k, "").strip()
              for k in ("version", "summary", "body")), 422, "Complete the approved document.")
        db.execute(select(accounts).where(accounts.c.role == "administrator")
                   .order_by(accounts.c.id).with_for_update())
        check(not db.scalar(select(documents.c.id).where(documents.c.name == name,
              documents.c.version == data["version"])), 409, "Version already exists.")
        db.execute(update(documents).where(documents.c.name == name).values(current=False))
        target = uid()
        db.execute(documents.insert().values(id=target, name=name, version=data["version"],
                   summary=data["summary"], body=data["body"], current=True, effective=now()))
        record(db, user, "published", target)

    return forecast, authorized, analyst, probe

