"""Provision local demo accounts or the initial workspace administrator."""
import argparse
import os
import json
import time
from pathlib import Path
from getpass import getpass
from alembic import command
from alembic.config import Config
from sqlalchemy import select

from workspace import hasher
from workspace_db import database, seed, accounts, documents


def initialize(email, role, password, grants, policies=None):
    command.upgrade(Config("alembic.ini"), "head")
    with database().begin() as db:
        if os.getenv("RETAIL_LOCAL") == "1" and not db.scalar(select(documents.c.id)):
            seed(db)
        if policies and not db.scalar(select(documents.c.id)):
            approved = json.loads(Path(policies).read_text(encoding="utf8"))
            for name in ("Terms of Use", "Acceptable Use", "Privacy Notice"):
                doc = approved[name]
                if not all(doc[k].strip() for k in ("version", "body", "summary")):
                    raise ValueError("Incomplete policy")
                db.execute(documents.insert().values(name=name, version=doc["version"],
                           body=doc["body"], summary=doc["summary"], current=True, effective=int(time.time())))
        if db.scalar(select(accounts.c.id).where(accounts.c.email == email)):
            raise ValueError("Account already exists")
        db.execute(accounts.insert().values(email=email, password=hasher.hash(password),
                                           grants=grants, role=role))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("email")
    parser.add_argument("role", choices=["administrator", "analyst", "planner"])
    parser.add_argument("--grant", nargs=2, action="append", default=[])
    parser.add_argument("--policies")
    args = parser.parse_args()
    if os.getenv("RETAIL_LOCAL") != "1" and args.role != "administrator":
        parser.error("Use invitations after creating the production administrator.")
    if args.role == "administrator" and not os.getenv("RETAIL_KEY"):
        parser.error("Set RETAIL_KEY before provisioning an administrator.")
    password = getpass("New password (12+ characters): ")
    if len(password) < 12 or password != getpass("Confirm password: "):
        parser.error("Passwords must match and contain at least 12 characters.")
    initialize(args.email.strip().lower(), args.role, password, args.grant, args.policies)
