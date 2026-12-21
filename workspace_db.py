"""One isolated RetailIQ workspace per database and forecast bundle."""
import os
from uuid import uuid4

from sqlalchemy import (Column, BigInteger, Integer, String, Boolean, JSON, MetaData, Table,
                        ForeignKey, create_engine, UniqueConstraint)

metadata = MetaData()


def uid():
    return uuid4().hex


def table(name, *fields):
    return Table(name, metadata, Column("id", String, primary_key=True, default=uid), *fields)


def subject():
    return Column("subject", ForeignKey("accounts.id"), nullable=False, index=True)


accounts = table("accounts",
    Column("email", String, nullable=False, unique=True),
    Column("password", String), Column("role", String, nullable=False),
    Column("grants", JSON, nullable=False), Column("disabled", Boolean, default=False),
    Column("factor", String), Column("last_step", Integer, default=-1))

sessions = table("sessions", subject(), Column("digest", String, unique=True),
    Column("expires", Integer), Column("issued", Integer), Column("stage", String),
    Column("pending", String))

links = table("links", subject(), Column("digest", String, unique=True), Column("expires", Integer))
limits = table("limits", Column("hits", Integer), Column("expires", Integer))

documents = table("documents", Column("name", String), Column("version", String),
    Column("body", String), Column("summary", String), Column("effective", Integer),
    Column("current", Boolean), UniqueConstraint("name", "version"))

events = table("events", subject(), Column("workspace", String), Column("action", String),
    Column("target", String), Column("locale", String), Column("at", BigInteger),
    Column("once", String, unique=True))

tickets = table("tickets", subject(), Column("kind", String), Column("status", String),
    Column("at", Integer), Column("note", String))


def database():
    return create_engine(os.getenv("RETAIL_DATABASE", "sqlite:///./retailiq.db"), pool_pre_ping=True)


def seed(conn):
    for name, text in {
        "Terms of Use": "Use this workspace only for assigned retail planning tasks. Historical estimates must never be used to place orders.",
        "Acceptable Use": "Keep credentials private. Access only assigned products. Do not redistribute sales or model data.",
        "Privacy Notice": "This demonstration records your account, sessions, policy decisions and support requests. Contact your workspace administrator to review or correct them."
    }.items():
        conn.execute(documents.insert().values(name=name, body=text, version="demo-1",
                     summary="Draft for local review only", current=True, effective=0))
