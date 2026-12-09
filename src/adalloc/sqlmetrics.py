"""DuckDB access to the SQL metric definitions in sql/."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def read_sql(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8")


def _con(arms: pd.DataFrame | None = None, econ_tbl: pd.DataFrame | None = None):
    con = duckdb.connect(":memory:")
    if arms is not None:
        con.register("arms", arms)
    if econ_tbl is not None:
        con.register("econ", econ_tbl)
    return con


def event_money(events: pd.DataFrame, arms: pd.DataFrame, econ_tbl: pd.DataFrame) -> pd.DataFrame:
    """Return events with the SQL-defined money components and net_cents."""
    con = _con(arms, econ_tbl)
    con.register("events", events)
    con.execute(read_sql("10_money.sql"))
    out = con.execute("SELECT * FROM event_net").df()
    con.close()
    return out


def policy_summary(events: pd.DataFrame, arms, econ_tbl) -> pd.DataFrame:
    con = _con(arms, econ_tbl)
    con.register("events", events)
    con.execute(read_sql("10_money.sql"))
    out = con.execute(read_sql("20_policy_summary.sql")).df()
    con.close()
    return out


def budget_summary(campaign_day: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(":memory:")
    con.register("campaign_day", campaign_day)
    out = con.execute(read_sql("30_budget.sql")).df()
    con.close()
    return out


def ope_sql(ope_rows: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(":memory:")
    con.register("ope_rows", ope_rows)
    out = con.execute(read_sql("40_ope.sql")).df()
    con.close()
    return out
