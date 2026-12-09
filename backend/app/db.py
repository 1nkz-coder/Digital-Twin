"""Database tables. Uses DATABASE_URL (Neon Postgres in production); falls back to a local
SQLite file for development."""
import os
from sqlalchemy import (create_engine, MetaData, Table, Column, String, Float, Integer, DateTime,
                        Boolean, Text, JSON, UniqueConstraint, Index)

url = os.environ.get("DATABASE_URL", "sqlite:///./twin_dev.db")
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql+psycopg://", 1)
elif url.startswith("postgresql://"):
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
engine = create_engine(url, pool_pre_ping=True, pool_size=3, max_overflow=2) if not url.startswith("sqlite") \
    else create_engine(url, connect_args={"check_same_thread": False})
meta = MetaData()

readings = Table(
    "readings", meta,
    Column("id", Integer, primary_key=True), Column("device_id", String(64), nullable=False),
    Column("ts", DateTime, nullable=False),
    *[Column(c, Float) for c in ("G", "Ta", "ws", "RH", "T1", "T2", "T3", "T4", "T5",
                                 "pv_P", "pv_I", "pv_V", "pvt_P", "pvt_I", "pvt_V", "flow")],
    Column("truth_label", Integer),            # replay only: injected fault class (hidden from the models)
    UniqueConstraint("device_id", "ts"), Index("ix_readings_dev_ts", "device_id", "ts"))

outputs = Table(
    "outputs", meta,
    Column("id", Integer, primary_key=True), Column("device_id", String(64), nullable=False),
    Column("ts", DateTime, nullable=False),
    Column("pA", JSON), Column("zB", Float), Column("sC", Float), Column("z_targets", JSON),
    Column("a_contrib", JSON), Column("c_share", JSON), Column("pred", JSON),
    Column("status", Integer), Column("fault_class", Integer), Column("explanation", Text),
    UniqueConstraint("device_id", "ts"), Index("ix_outputs_dev_ts", "device_id", "ts"))

alerts = Table(
    "alerts", meta,
    Column("id", Integer, primary_key=True), Column("device_id", String(64), nullable=False),
    Column("start_ts", DateTime, nullable=False), Column("end_ts", DateTime),
    Column("max_status", Integer), Column("fault_class", Integer), Column("explanation", Text),
    Column("open", Boolean, default=True),
    Column("confirmed", Boolean), Column("outcome", Text), Column("note", Text), Column("reviewed_at", DateTime))


def init():
    meta.create_all(engine)
    if engine.dialect.name == "postgresql":   # columns added after the first deploy
        from sqlalchemy import text
        with engine.begin() as c:
            c.execute(text("ALTER TABLE outputs ADD COLUMN IF NOT EXISTS pred JSON"))
