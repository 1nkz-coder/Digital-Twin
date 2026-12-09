"""FastAPI service for the PVT Digital Twin.

Data flow: a device (the Raspberry Pi on the rig, or the built-in replay of the 2019 test
data) posts 15-minute records -> they are stored -> the twin scores them with Models A, B
and C -> the decision layer gives Normal / Warning / Fault with an explanation -> alerts
are opened and closed -> the dashboard reads everything through the GET endpoints."""
import os, gzip, hmac, threading, time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import select, insert, update, and_, func, delete

from . import db
from .engine import DeployedTwin, RAW

app = FastAPI(title="PVT Digital Twin API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])

TWIN = DeployedTwin()
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
DEVICE_TOKENS = dict(p.split(":", 1) for p in os.environ.get("DEVICE_TOKENS", "").split(",") if ":" in p)
REPLAY_FILE = Path(__file__).resolve().parents[1] / "replay" / "griffin_test_rep0.csv.gz"
REPLAY_DEVICE = "replay-2019"
HISTORY = timedelta(days=2)
_lock = threading.Lock()


class Record(BaseModel):
    ts: datetime
    G: Optional[float] = None; Ta: Optional[float] = None; ws: Optional[float] = None; RH: Optional[float] = None
    T1: Optional[float] = None; T2: Optional[float] = None; T3: Optional[float] = None
    T4: Optional[float] = None; T5: Optional[float] = None
    pv_P: Optional[float] = None; pv_I: Optional[float] = None; pv_V: Optional[float] = None
    pvt_P: Optional[float] = None; pvt_I: Optional[float] = None; pvt_V: Optional[float] = None
    flow: Optional[float] = None


class Ingest(BaseModel):
    device_id: str
    records: List[Record]


class Review(BaseModel):
    confirmed: bool
    outcome: Optional[str] = None
    note: Optional[str] = None


def _check(token: Optional[str], expected: str):
    if not expected or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(401, "invalid token")


@app.on_event("startup")
def startup():
    db.init()
    iv = float(os.environ.get("REPLAY_INTERVAL_S", "0"))
    if iv > 0:
        threading.Thread(target=_replay_loop, args=(iv,), daemon=True).start()


# ------------------------------------------------------------------ processing
def _store(device_id, rows: List[dict]):
    with db.engine.begin() as c:
        have = {r[0] for r in c.execute(select(db.readings.c.ts).where(and_(
            db.readings.c.device_id == device_id, db.readings.c.ts.in_([r["ts"] for r in rows]))))}
        new = [dict(r, device_id=device_id) for r in rows if r["ts"] not in have]
        if new: c.execute(insert(db.readings), new)
    return len(new)


def _process(device_id):
    """Score every stored reading of the device that has no output yet."""
    with _lock, db.engine.begin() as c:
        last_out = c.execute(select(func.max(db.outputs.c.ts)).where(db.outputs.c.device_id == device_id)).scalar()
        q = select(db.readings).where(db.readings.c.device_id == device_id)
        if last_out is not None:
            q = q.where(db.readings.c.ts > last_out)
        pending = pd.DataFrame(c.execute(q.order_by(db.readings.c.ts)).mappings().all())
        if pending.empty: return 0
        start = pending.ts.min() - HISTORY
        hist = pd.DataFrame(c.execute(select(db.readings).where(and_(
            db.readings.c.device_id == device_id, db.readings.c.ts >= start)).order_by(db.readings.c.ts)).mappings().all())
        recs = TWIN.score_last(hist[["ts"] + RAW], n_new=len(pending))
        c.execute(insert(db.outputs), [dict(device_id=device_id, ts=r["ts"].to_pydatetime(), pA=r["pA"], zB=r["zB"], sC=r["sC"],
                                            z_targets=r["z_targets"], a_contrib=r["a_contrib"], c_share=r["c_share"], pred=r["pred"])
                                       for r in recs])
        outs = pd.DataFrame(c.execute(select(db.outputs).where(and_(
            db.outputs.c.device_id == device_id, db.outputs.c.ts >= start)).order_by(db.outputs.c.ts)).mappings().all())
        status, cls = TWIN.fuse(outs)
        n_new = len(recs)
        for i in range(len(outs) - n_new, len(outs)):
            rec = outs.iloc[i].to_dict(); st, k = int(status[i]), int(cls[i])
            text = TWIN.explain(rec, st, k) if st > 0 else ""
            c.execute(update(db.outputs).where(db.outputs.c.id == int(rec["id"])).values(status=st, fault_class=k, explanation=text))
            _update_alerts(c, device_id, rec["ts"], st, k, text)
    return n_new


def _update_alerts(c, device_id, ts, st, k, text):
    op = c.execute(select(db.alerts).where(and_(db.alerts.c.device_id == device_id, db.alerts.c.open == True))  # noqa: E712
                   .order_by(db.alerts.c.id.desc())).mappings().first()
    if st > 0:
        if op is None:
            c.execute(insert(db.alerts).values(device_id=device_id, start_ts=ts, end_ts=ts, max_status=st,
                                               fault_class=k if k > 0 else None, explanation=text, open=True))
        else:
            vals = dict(end_ts=ts, max_status=max(op["max_status"] or 0, st))
            if k > 0 or st >= (op["max_status"] or 0): vals.update(explanation=text)
            if k > 0: vals.update(fault_class=k)
            c.execute(update(db.alerts).where(db.alerts.c.id == op["id"]).values(**vals))
    elif op is not None:
        c.execute(update(db.alerts).where(db.alerts.c.id == op["id"]).values(open=False))


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    with db.engine.connect() as c:
        n = c.execute(select(func.count()).select_from(db.readings)).scalar()
    return dict(ok=True, readings=n, models=["A: XGBoost", "B: LSTM (ONNX)", "C: LSTM autoencoder (ONNX)"])


@app.post("/api/ingest")
def ingest(body: Ingest, x_device_token: Optional[str] = Header(None)):
    _check(x_device_token, DEVICE_TOKENS.get(body.device_id, ""))
    rows = [r.model_dump() for r in body.records]
    for r in rows: r["ts"] = r["ts"].replace(tzinfo=None)
    n = _store(body.device_id, rows)
    return dict(stored=n, processed=_process(body.device_id))


@app.get("/api/devices")
def devices():
    with db.engine.connect() as c:
        rows = c.execute(select(db.readings.c.device_id, func.max(db.readings.c.ts), func.count())
                         .group_by(db.readings.c.device_id)).all()
    return [dict(device_id=d, last_ts=t, n=n) for d, t, n in rows]


def _series(device_id, hours):
    with db.engine.connect() as c:
        last = c.execute(select(func.max(db.readings.c.ts)).where(db.readings.c.device_id == device_id)).scalar()
        if last is None: return pd.DataFrame()
        start = last - timedelta(hours=hours)
        r = pd.DataFrame(c.execute(select(db.readings).where(and_(db.readings.c.device_id == device_id, db.readings.c.ts > start))
                                   .order_by(db.readings.c.ts)).mappings().all())
        o = pd.DataFrame(c.execute(select(db.outputs.c.ts, db.outputs.c.status, db.outputs.c.fault_class, db.outputs.c.zB,
                                          db.outputs.c.sC, db.outputs.c.explanation, db.outputs.c.pA, db.outputs.c.z_targets,
                                          db.outputs.c.pred)
                                   .where(and_(db.outputs.c.device_id == device_id, db.outputs.c.ts > start))).mappings().all())
    if o.empty: return r
    for col, pre in (("pred", ""), ("z_targets", "z_")):
        if col in o:
            ex = pd.DataFrame([d if isinstance(d, dict) else {} for d in o.pop(col)], index=o.index)
            o = o.join(ex.add_prefix(pre))
    return r.merge(o, on="ts", how="left")


def _clean(df):
    df = df.replace({np.nan: None})
    return [{k: (v.isoformat() if isinstance(v, (pd.Timestamp, datetime)) else v) for k, v in rec.items()} for rec in df.to_dict("records")]


@app.get("/api/series")
def series(device_id: str = REPLAY_DEVICE, hours: int = Query(48, le=24 * 14)):
    df = _series(device_id, hours)
    if df.empty: return []
    df = df.drop(columns=[c for c in ("id", "device_id") if c in df])
    if "pA" in df:
        df["p_fault"] = [None if p is None or (isinstance(p, float) and np.isnan(p)) else float(max(p[1:])) for p in df.pop("pA")]
    return _clean(df)


@app.get("/api/latest")
def latest(device_id: str = REPLAY_DEVICE):
    df = _series(device_id, 1)
    if df.empty: return {}
    last = df.tail(1)
    rec = _clean(last.drop(columns=["id", "device_id", "pA"], errors="ignore"))[0]
    p = last["pA"].iloc[0] if "pA" in last else None
    rec["p_fault"] = float(max(p[1:])) if isinstance(p, list) else None
    rec["classes"] = TWIN.cfg["classes"]
    return rec


@app.get("/api/alerts")
def alerts(device_id: str = REPLAY_DEVICE, limit: int = Query(50, le=500)):
    with db.engine.connect() as c:
        rows = c.execute(select(db.alerts).where(db.alerts.c.device_id == device_id)
                         .order_by(db.alerts.c.id.desc()).limit(limit)).mappings().all()
    return _clean(pd.DataFrame(rows)) if rows else []


@app.post("/api/alerts/{alert_id}/review")
def review(alert_id: int, body: Review, x_admin_token: Optional[str] = Header(None)):
    _check(x_admin_token, ADMIN_TOKEN)
    with db.engine.begin() as c:
        c.execute(update(db.alerts).where(db.alerts.c.id == alert_id).values(
            confirmed=body.confirmed, outcome=body.outcome, note=body.note, reviewed_at=datetime.utcnow()))
    return dict(ok=True)


# ------------------------------------------------------------------ replay of the 2019 test data
def _replay_frame():
    return pd.read_csv(REPLAY_FILE, parse_dates=["ts"])


def replay_step(n=1):
    R = _replay_frame()
    with db.engine.connect() as c:
        last = c.execute(select(func.max(db.readings.c.ts)).where(db.readings.c.device_id == REPLAY_DEVICE)).scalar()
    nxt = R[R.ts > last] if last is not None else R
    if nxt.empty: return dict(done=True)
    rows = nxt.head(n)
    recs = [dict({k: (None if pd.isna(v) else float(v)) for k, v in r.items() if k in RAW},
                 ts=r["ts"].to_pydatetime(), truth_label=int(r["label"])) for _, r in rows.iterrows()]
    _store(REPLAY_DEVICE, recs)
    return dict(done=False, stored=len(recs), processed=_process(REPLAY_DEVICE), last_ts=str(rows.ts.iloc[-1]))


def _replay_loop(interval):
    while True:
        try:
            replay_step(1)
        except Exception as e:  # keep the loop alive; the error is visible in the logs
            print("replay error:", e, flush=True)
        time.sleep(interval)


@app.post("/api/replay/step")
def api_replay_step(n: int = Query(4, ge=1, le=96), x_admin_token: Optional[str] = Header(None)):
    _check(x_admin_token, ADMIN_TOKEN)
    return replay_step(n)


@app.post("/api/replay/reset")
def api_replay_reset(x_admin_token: Optional[str] = Header(None)):
    _check(x_admin_token, ADMIN_TOKEN)
    with db.engine.begin() as c:
        for t in (db.outputs, db.alerts, db.readings):
            c.execute(delete(t).where(t.c.device_id == REPLAY_DEVICE))
    return dict(ok=True)


# ------------------------------------------------------------------ summary for the overview and degradation views
@app.get("/api/summary")
def summary(device_id: str = REPLAY_DEVICE):
    with db.engine.connect() as c:
        r = pd.DataFrame(c.execute(select(db.readings).where(db.readings.c.device_id == device_id)
                                   .order_by(db.readings.c.ts)).mappings().all())
        o = pd.DataFrame(c.execute(select(db.outputs.c.ts, db.outputs.c.status, db.outputs.c.pred)
                                   .where(db.outputs.c.device_id == device_id)).mappings().all())
        al = pd.DataFrame(c.execute(select(db.alerts.c.max_status, db.alerts.c.fault_class)
                                    .where(db.alerts.c.device_id == device_id)).mappings().all())
    if r.empty: return dict(n_records=0)
    if not o.empty:
        ex = pd.DataFrame([d if isinstance(d, dict) else {} for d in o.pop("pred")], index=o.index)
        r = r.merge(o.join(ex), on="ts", how="left")
    r["ts"] = pd.to_datetime(r.ts); day = r.G >= 50
    span = r.ts.dt.date.nunique() * 96          # records expected on the days that have data
    st = r.status.dropna().astype(int) if "status" in r else pd.Series(dtype=int)
    out = dict(first_ts=r.ts.min().isoformat(), last_ts=r.ts.max().isoformat(), n_records=int(len(r)),
               n_daytime=int(day.sum()), completeness=float(len(r) / span),
               status_counts={str(k): int(v) for k, v in st[day.reindex(st.index, fill_value=False)].value_counts().items()},
               alerts=dict(total=int(len(al)), fault=int((al.max_status == 2).sum()) if len(al) else 0,
                           warning=int((al.max_status == 1).sum()) if len(al) else 0,
                           by_class={str(int(k)): int(v) for k, v in al.fault_class.dropna().value_counts().items()} if len(al) else {},
                           unclassified=int(al.fault_class.isna().sum()) if len(al) else 0),
               means={k: (float(r.loc[day, k].mean()) if k in r and r.loc[day, k].notna().any() else None)
                      for k in ("T1", "T2", "T3", "T4", "T5", "Ta", "G", "ws", "RH", "pv_P", "pvt_P")},
               peak_G=float(r.G.max()) if r.G.notna().any() else None)
    out["means"]["dT"] = float((r.T3 - r.T1)[day].mean()) if day.any() else None
    # daily energy, insolation and performance index (measured / physics-expected), CUSUM as in Chapter 3
    dg = TWIN.cfg.get("degradation", {}); g = r[r.G >= dg.get("G_min", 300)].copy(); days = []
    r["date"] = r.ts.dt.date; g["date"] = g.ts.dt.date
    for d, x in r.groupby("date"):
        row = dict(date=str(d), H=float(x.G.clip(lower=0).sum() * 0.25 / 1000),
                   E_pv=float(x.pv_P.clip(lower=0).sum() * 0.25), E_pvt=float(x.pvt_P.clip(lower=0).sum() * 0.25))
        gx = g[g.date == d]
        n_fault = int((x.status == 2).sum()) if "status" in x else 0
        xd = x[x.G >= 50]
        row.update(n_day=int(len(xd)), n_warn=int((xd.status == 1).sum()) if "status" in xd else 0,
                   n_fault=int((xd.status == 2).sum()) if "status" in xd else 0,
                   dT=float((xd.T3 - xd.T1).mean()) if len(xd) else None)
        row["acute_fault"] = n_fault >= 4          # >= 1 h of Fault status: left out of the slow-degradation index
        for m in ("pv", "pvt"):
            e = gx.get(f"phys_{m}_P")
            ok = e is not None and len(gx) >= 8 and e.sum() > 0 and not row["acute_fault"]
            row[f"PI_{m}"] = float(gx[f"{m}_P"].sum() / e.sum()) if ok else None
        days.append(row)
    for m in ("pv", "pvt"):
        s_ = 0.0
        for row in days:
            v = row[f"PI_{m}"]
            if v is not None and dg: s_ = max(0.0, s_ + (dg["mu"] - v) - dg["k"])
            row[f"cusum_{m}"] = s_
    out["daily"] = days; out["degradation_ref"] = dg
    return out
