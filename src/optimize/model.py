# -*- coding: utf-8 -*-
"""
基准融资模型（模块 C/F）· 两阶段随机规划

阶段：
  一阶段（先于需求实现，但已知 AI 预测精度 σ）：决定自有(直购)机队 N_buy；
  二阶段（逐情景、逐周租用）：在情景 s 下按实际需求租用 N_lease_{t,s}。
约束：S_buy_{t,s} ≤ cap_t·N_buy；S_buy ≤ D_{t,s}；S_buy+S_lease = D_{t,s}；S_lease ≤ cap_t·N_lease_{t,s}。
目标：min  c_buy·N_buy + (1/S)Σ_s [ Σ_t (c_lease·N_lease_{t,s} + c_op_buy·S_buy_{t,s} + c_op_lease·S_lease_{t,s}) ]
意义：直购需在不确定需求下"先建刚性产能"，租赁可在需求实现后"按需调"——
     这就是命题1（σ↑→灵活性溢价↑→更偏租赁）的机理来源。σ 越大，直购越不敢多买。

求解：scipy.optimize.milp（HiGHS）。
"""
import os
import math
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from _calib import get_lease_rate, annualized_cfix

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(BASE, "data", "processed")
SYN = os.path.join(PROC, "synthetic")
UNC = os.path.join(PROC, "uncertainty")

PARAMS = {
    "q": 0.085, "m": 9, "days": 6,
    "c_fix": 200000.0, "c_fleet": 100000.0, "life": 8, "maint_buy": 2000.0,
    "lease_rate": get_lease_rate(), "c_op_buy": 6.0, "c_op_lease": 8.0,
    "c_fix_life": 10, "c_fix_annualized": True,
    "eta_station": "哈尔滨(黑龙江)", "eta_mode": "worst",
    "demand_mode": "mean", "k": 0.0, "time_limit": 60,
    "fleet_integer": True,
}


def lease_annual_factor(r, life):
    return r / (1.0 - (1.0 + r) ** (-life))


def load_instance(params=None):
    p = dict(PARAMS)
    if params:
        p.update(params)
    layout = pd.read_csv(os.path.join(SYN, "synthetic_layout.csv"))
    dstat = pd.read_csv(os.path.join(UNC, "demand_point_weekly_stats.csv"))
    eta = pd.read_csv(os.path.join(UNC, "eta_bounds_by_week.csv"))

    pmap = dict(zip(layout["point_id"], layout["depot_id"]))
    dstat["depot_id"] = dstat["point_id"].map(pmap)
    agg = dstat.groupby(["depot_id", "week"], as_index=False).agg(
        mean=("mean", "sum"), std=("std", "sum"), dmax=("max", "sum"))
    if p["demand_mode"] == "mean":
        agg["D"] = agg["mean"]
    elif p["demand_mode"] == "sigma":
        agg["D"] = (agg["mean"] + p["k"] * agg["std"]).clip(lower=0)
    elif p["demand_mode"] == "no_ai":
        agg["D"] = agg["dmax"]
    else:
        raise ValueError("demand_mode 非法")

    D = agg.groupby("week")["D"].sum().sort_index()
    weeks = list(D.index)
    es = eta[eta["station_name"] == p["eta_station"]]
    eta_col = "eta_worst" if p["eta_mode"] == "worst" else "eta_med"
    eta_week = dict(zip(es["week"], es[eta_col]))
    cap = {t: p["m"] * p["days"] * p["q"] * eta_week[t] for t in weeks}
    n_depots = layout["depot_id"].nunique()
    return p, weeks, cap, D.to_dict(), n_depots, layout


def solve(params=None):
    p, weeks, cap, D, n_depots, layout = load_instance(params)
    T = len(weeks)
    buy_annual = p["c_fleet"] / p["life"] + p["maint_buy"]
    lease_annual = p["c_fleet"] * lease_annual_factor(p["lease_rate"], p["life"])
    lease_week = lease_annual / 52.0
    cpb = p["c_op_buy"] / p["q"]
    cpl = p["c_op_lease"] / p["q"]

    # 变量：Nbuy | Nlease_t | Sbuy_t | Slease_t
    i_nb = 0
    i_nl = {t: 1 + k for k, t in enumerate(weeks)}
    base_sb = 1 + T
    i_sb = {t: base_sb + k for k, t in enumerate(weeks)}
    base_sl = base_sb + T
    i_sl = {t: base_sl + k for k, t in enumerate(weeks)}
    nvar = 1 + 3 * T

    c = np.zeros(nvar)
    c[i_nb] = buy_annual
    for t in weeks:
        c[i_nl[t]] = lease_week
        c[i_sb[t]] = cpb
        c[i_sl[t]] = cpl

    nmax = int(math.ceil(max(D.values()) / min(cap.values()))) + 2
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        lb.append(lo); ub.append(hi); r += 1

    for t in weeks:
        dt = D[t]
        add([(i_sb[t], 1.0), (i_nb, -cap[t])], -np.inf, 0.0)
        add([(i_sb[t], 1.0)], -np.inf, dt)
        add([(i_sb[t], 1.0), (i_sl[t], 1.0)], dt, dt)
        add([(i_sl[t], 1.0), (i_nl[t], -cap[t])], -np.inf, 0.0)
    add([(i_nb, 1.0)], -np.inf, nmax)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    integrality = np.zeros(nvar)
    if p.get("fleet_integer", True):
        integrality[i_nb] = 1
    vlb = np.zeros(nvar)
    vub = np.full(nvar, np.inf)
    vub[i_nb] = nmax

    res = milp(c=c, constraints=cons, integrality=integrality,
               bounds=Bounds(vlb, vub), options={"time_limit": p["time_limit"], "disp": False})
    if not res.success:
        return {"status": res.message, "objective": None}

    x = res.x
    nbuy = int(round(x[i_nb])) if p.get("fleet_integer", True) else float(x[i_nb])
    nlease = {t: float(x[i_nl[t]]) for t in weeks}
    sbuy = {t: float(x[i_sb[t]]) for t in weeks}
    sleas = {t: float(x[i_sl[t]]) for t in weeks}

    total_dem = sum(D.values())
    owned = sum(sbuy.values()); leased = sum(sleas.values())
    max_lease = max(nlease.values())
    if p.get("c_fix_annualized", True):
        cfix = annualized_cfix(p["c_fix"], p["lease_rate"], p["c_fix_life"])
    else:
        cfix = p["c_fix"]
    obj = float(res.fun) + cfix * n_depots  # 固定成本单独计入（可年化）
    return {
        "status": "Optimal",
        "objective": round(obj, 1),
        "nbuy_total": nbuy,
        "max_lease_total": round(max_lease, 3),
        "mean_lease_total": round(float(np.mean(list(nlease.values()))), 3),
        "total_demand_t": round(total_dem, 3),
        "owned_served_t": round(owned, 3),
        "leased_served_t": round(leased, 3),
        "buy_share": round(owned / total_dem, 4) if total_dem > 0 else None,
        "cost_fix": round(cfix * n_depots, 1),
        "cost_buy": round(buy_annual * x[i_nb], 1),
        "cost_lease": round(lease_week * sum(nlease.values()), 1),
        "cost_op_buy": round(cpb * owned, 1),
        "cost_op_lease": round(cpl * leased, 1),
        "params": p,
    }


if __name__ == "__main__":
    import json
    res = solve()
    print(json.dumps({k: v for k, v in res.items() if k != "params"}, ensure_ascii=False, indent=2))
