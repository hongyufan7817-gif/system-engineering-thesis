# -*- coding: utf-8 -*-
"""
两阶段随机规划融资模型（模块 C/F 的核心求解器）。

阶段：
  一阶段（需求实现前，仅知预测精度 σ）：决定自有(直购)机队 N_buy；
  二阶段（逐情景 s、逐周 t 租用）：按实际需求租用 N_lease_{t,s}。
约束（每情景 s、每周 t）：
  S_buy_{t,s} ≤ cap_t·N_buy;  S_buy_{t,s} ≤ D_{t,s};
  S_buy_{t,s} + S_lease_{t,s} = D_{t,s};  S_lease_{t,s} ≤ cap_t·N_lease_{t,s}。
目标：
  min c_buy·N_buy + (1/|S|)Σ_s Σ_t [ c_lease·N_lease_{t,s} + c_op_buy·S_buy_{t,s} + c_op_lease·S_lease_{t,s} ]
机理：直购是"先建刚性产能"，租赁可"事后调"；σ↑ → 直购不敢多买 → 更偏租赁（命题1）。

求解：scipy.optimize.milp（HiGHS）。N_buy 为整数，其余连续。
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
    "eta_station": "哈尔滨(黑龙江)", "eta_mode": "worst",
    "sigma": 0.15,              # 需求相对不确定性（用于情景生成）
    "n_scenarios": 30, "seed": 7, "time_limit": 120,
    "fleet_integer": False,     # 机队是否整数；默认连续（容量份额可调）
    "demand_scale": 1.0,        # 需求规模缩放 λ（敏感性用）
    "mean_preserve": False,     # 情景是否做均值守恒归一化（默认否，保持原口径）
    "c_fix_life": 10, "c_fix_annualized": True,
}


def lease_annual_factor(r, life):
    return r / (1.0 - (1.0 + r) ** (-life))


def load_base(params=None):
    p = dict(PARAMS)
    if params:
        p.update(params)
    layout = pd.read_csv(os.path.join(SYN, "synthetic_layout.csv"))
    dstat = pd.read_csv(os.path.join(UNC, "demand_point_weekly_stats.csv"))
    eta = pd.read_csv(os.path.join(UNC, "eta_bounds_by_week.csv"))
    pmap = dict(zip(layout["point_id"], layout["depot_id"]))
    dstat["depot_id"] = dstat["point_id"].map(pmap)
    wk = dstat.groupby(["depot_id", "week"], as_index=False).agg(
        mean=("mean", "sum"), std=("std", "sum"))
    D_mean = wk.groupby("week")["mean"].sum().sort_index() * p.get("demand_scale", 1.0)
    weeks = list(D_mean.index)
    es = eta[eta["station_name"] == p["eta_station"]]
    eta_col = "eta_worst" if p["eta_mode"] == "worst" else "eta_med"
    eta_week = dict(zip(es["week"], es[eta_col]))
    cap = {t: p["m"] * p["days"] * p["q"] * eta_week[t] for t in weeks}
    n_depots = layout["depot_id"].nunique()
    return p, weeks, cap, D_mean.to_dict(), n_depots, layout


def make_scenarios(D_mean, weeks, sigma, n_scenarios, seed, mean_preserve=False):
    """需求情景：D_{t,s} = D_mean_t * (1 + sigma*eps)，eps~N(0,1)。sigma 即不确定性大小。

    mean_preserve=True 时，对截断后的情景按周重新归一化，使每周跨情景均值精确等于基准
    D_mean_t（消除大 sigma 下"截断负尾导致的均值下偏"），满足"均值与基准保持一致"的口径。
    """
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 1.0, size=(n_scenarios, len(weeks)))
    D = np.zeros((n_scenarios, len(weeks)))
    base = np.array([D_mean[t] for t in weeks])
    for s in range(n_scenarios):
        D[s] = np.clip(base * (1.0 + sigma * eps[s]), 0.0, None)
    if mean_preserve:
        col_mean = D.mean(axis=0)
        scale = np.where(col_mean > 1e-9, base / col_mean, 1.0)
        D = D * scale[None, :]
    return D


def solve(params=None, sigma=None, scenarios=None):
    p, weeks, cap, D_mean, n_depots, layout = load_base(params)
    if sigma is None:
        sigma = p["sigma"]
    if scenarios is None:
        D = make_scenarios(D_mean, weeks, sigma, p["n_scenarios"], p["seed"],
                           mean_preserve=p.get("mean_preserve", False))
    else:
        D = scenarios
    S, T = D.shape
    buy_annual = p["c_fleet"] / p["life"] + p["maint_buy"]
    lease_week = p["c_fleet"] * lease_annual_factor(p["lease_rate"], p["life"]) / 52.0
    cpb = p["c_op_buy"] / p["q"]
    cpl = p["c_op_lease"] / p["q"]

    # 变量：N_buy(1) | N_lease_{s,t} | S_buy_{s,t} | S_lease_{s,t}
    i_nb = 0
    base_nl = 1
    i_nl = {(s, t): base_nl + s * T + k for s in range(S) for k, t in enumerate(weeks)}
    base_sb = 1 + S * T
    i_sb = {(s, t): base_sb + s * T + k for s in range(S) for k, t in enumerate(weeks)}
    base_sl = base_sb + S * T
    i_sl = {(s, t): base_sl + s * T + k for s in range(S) for k, t in enumerate(weeks)}
    nvar = 1 + 3 * S * T

    w = 1.0 / S
    c = np.zeros(nvar)
    c[i_nb] = buy_annual
    for s in range(S):
        for t in weeks:
            c[i_nl[s, t]] = w * lease_week
            c[i_sb[s, t]] = w * cpb
            c[i_sl[s, t]] = w * cpl

    nmax = int(math.ceil(D.max() / min(cap.values()))) + 2
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        lb.append(lo); ub.append(hi); r += 1

    for s in range(S):
        for k, t in enumerate(weeks):
            dt = D[s, k]
            add([(i_sb[s, t], 1.0), (i_nb, -cap[t])], -np.inf, 0.0)
            add([(i_sb[s, t], 1.0)], -np.inf, dt)
            add([(i_sb[s, t], 1.0), (i_sl[s, t], 1.0)], dt, dt)
            add([(i_sl[s, t], 1.0), (i_nl[s, t], -cap[t])], -np.inf, 0.0)
    add([(i_nb, 1.0)], -np.inf, nmax)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    integrality = np.zeros(nvar)
    if p.get("fleet_integer", False):
        integrality[i_nb] = 1
    if p.get("lease_integer", False):
        for key in i_nl:
            integrality[i_nl[key]] = 1
    vlb = np.zeros(nvar); vub = np.full(nvar, np.inf); vub[i_nb] = nmax

    res = milp(c=c, constraints=cons, integrality=integrality,
               bounds=Bounds(vlb, vub), options={"time_limit": p["time_limit"], "disp": False})
    if not res.success:
        return {"status": res.message, "objective": None, "sigma": sigma}

    x = res.x
    nbuy = int(round(x[i_nb])) if p.get("fleet_integer", False) else float(x[i_nb])
    buy_cost = buy_annual * x[i_nb]
    owned = sum(x[i_sb[s, t]] for s in range(S) for t in weeks) / S
    leased = sum(x[i_sl[s, t]] for s in range(S) for t in weeks) / S
    mean_nlease = sum(x[i_nl[s, t]] for s in range(S) for t in weeks) / (S * T)
    max_nlease = max(x[i_nl[s, t]] for s in range(S) for t in weeks)
    total_dem = float(D.sum() / S)
    var_cost = float(res.fun) - buy_cost
    if p.get("c_fix_annualized", True):
        cfix = annualized_cfix(p["c_fix"], p["lease_rate"], p.get("c_fix_life", 10))
    else:
        cfix = p["c_fix"]
    return {
        "status": "Optimal", "sigma": sigma,
        "objective": round(float(res.fun) + cfix * n_depots, 1),
        "var_cost": round(var_cost, 1),
        "nbuy_total": nbuy,
        "mean_lease_total": round(mean_nlease, 3),
        "max_lease_total": round(max_nlease, 3),
        "total_demand_t": round(total_dem, 3),
        "owned_served_t": round(owned, 3), "leased_served_t": round(leased, 3),
        "buy_share": round(owned / total_dem, 4) if total_dem > 0 else None,
        "cost_buy": round(buy_cost, 1),
        "params": {"lease_rate": p["lease_rate"], "c_op_lease": p["c_op_lease"],
                   "sigma": sigma, "n_scenarios": S},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(solve(), ensure_ascii=False, indent=2, default=str))
