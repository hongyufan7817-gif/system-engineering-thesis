# -*- coding: utf-8 -*-
"""
多站点网络模型（E7 网络共享 / 5.2 跨站调拨成本 / E8 低温适配筛查的基础）。

与旧 twostage（把需求按周聚合成单一池）不同，本模型保留 8 个起降点的空间结构：
  - 每个起降点 j 服务其 2km 内需求点的周需求 D[j,t]；
  - 自有(直购)无人机可本地服务，也可跨站调拨（共享）；
  - 租赁无人机按站、按周租用。

决策：
  nbuy_j        : 站点 j 自有无人机数（整数）
  Nlease_{j,t}  : 站点 j 第 t 周租用无人机数
  flow_{k,j,t}  : 站点 k 自有产能服务站点 j 需求的运量（吨）
  lease_{j,t}   : 站点 j 用租赁产能服务的运量（吨）

口径（按学姐要求校准）：
  - 租赁利率默认取已核实样本中位数（≈4.11%），见 get_lease_rate()；
  - 开点固定成本 c_fix 按年化资本成本计入：c_fix·r/(1-(1+r)^{-life_fix})。

模式：
  sharing=True  允许跨站调拨（共享）；跨站运量按 transfer_cost（元/吨）计费；
  sharing=False 仅本地服务（各站独立），等价于每个站点独立配置。
"""
import os
import math
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(BASE, "data", "processed")
SYN = os.path.join(PROC, "synthetic")
UNC = os.path.join(PROC, "uncertainty")

PARAMS = {
    "q": 0.085, "days": 6,
    "c_fleet": 100000.0, "life": 8, "maint_buy": 2000.0,
    "lease_rate": None,          # None -> 用已核实样本中位数
    "c_op_buy": 6.0, "c_op_lease": 8.0,
    "c_fix": 200000.0,           # 元/站（一次性建设），按年化计入
    "c_fix_life": 10, "c_fix_annualized": True,
    "eta_station": "哈尔滨(黑龙江)", "eta_mode": "worst",
    "time_limit": 120,
}


def lease_annual_factor(r, life):
    return r / (1.0 - (1.0 + r) ** (-life))


def get_lease_rate():
    """已核实租赁样本的中位数（%）；无则回退 4.11%。"""
    try:
        df = pd.read_csv(os.path.join(PROC, "lease_rates.csv"))
        use = df[(df["usable"] == 1) & df["rate_point_pct"].notna()]
        if len(use) > 0:
            return float(use["rate_point_pct"].median()) / 100.0
    except Exception:
        pass
    return 0.0411


def load_network(params=None):
    p = dict(PARAMS)
    if params:
        p.update(params)
    if p["lease_rate"] is None:
        p["lease_rate"] = get_lease_rate()

    layout = pd.read_csv(os.path.join(SYN, "synthetic_layout.csv"))
    truth = pd.read_csv(os.path.join(SYN, "synthetic_demand_truth.csv"))
    eta = pd.read_csv(os.path.join(UNC, "eta_bounds_by_week.csv"))

    # 需求：按情景平均到 (point, week)，再聚到 (depot, week)
    per_pt = truth.groupby(["point_id", "week"], as_index=False)["demand_t"].mean()
    pmap = dict(zip(layout["point_id"], layout["depot_id"]))
    per_pt["depot_id"] = per_pt["point_id"].map(pmap)
    dw = per_pt.groupby(["depot_id", "week"], as_index=False)["demand_t"].sum()
    depots = sorted(layout["depot_id"].unique())
    weeks = sorted(dw["week"].unique())
    D = np.zeros((len(depots), len(weeks)))
    jmap = {d: i for i, d in enumerate(depots)}
    wmap = {w: i for i, w in enumerate(weeks)}
    for _, row in dw.iterrows():
        D[jmap[row["depot_id"]], wmap[row["week"]]] = row["demand_t"]

    es = eta[eta["station_name"] == p["eta_station"]]
    eta_col = "eta_worst" if p["eta_mode"] == "worst" else "eta_med"
    eta_week = dict(zip(es["week"], es[eta_col]))
    unitcap = np.array([p["days"] * p["q"] * eta_week[w] for w in weeks])  # 每架每周产能(吨)
    eta_per_week = np.array([eta_week[w] for w in weeks])

    return p, depots, weeks, D, unitcap, eta_per_week


def solve_network(params=None, sharing=True, transfer_cost=0.0,
                  screen_eta_below=None, fallback_cost=0.0):
    """
    sharing=True 允许跨站调拨；transfer_cost 单位 元/吨（跨站运量）；
    screen_eta_below：若给定，产能效率 < 该阈值的周视为不可飞，其需求计入兜底成本。
    返回 dict，含 objective、各站 nbuy、共享节省、兜底成本等。
    """
    p, depots, weeks, D0, unitcap, eta_per_week = load_network(params)
    J, T = D0.shape
    D = D0.copy()
    excluded_demand = 0.0
    excluded_weeks = []
    if screen_eta_below is not None:
        for k, t in enumerate(weeks):
            if eta_per_week[k] < screen_eta_below:  # η 低于阈值视为不可飞
                excluded_demand += D[:, k].sum()
                D[:, k] = 0.0
                excluded_weeks.append(t)

    buy_annual = p["c_fleet"] / p["life"] + p["maint_buy"]
    lease_week = p["c_fleet"] * lease_annual_factor(p["lease_rate"], p["life"]) / 52.0
    cpb = p["c_op_buy"] / p["q"]
    cpl = p["c_op_lease"] / p["q"]
    # 年化开点成本
    if p["c_fix_annualized"]:
        c_fix_annual = p["c_fix"] * lease_annual_factor(p["lease_rate"], p["c_fix_life"])
    else:
        c_fix_annual = p["c_fix"] * 0  # 一次性不进年度目标
    fix_total = c_fix_annual * J

    # ---- 变量布局 ----
    # nbuy_j [J]
    i_nb = {j: j for j in range(J)}
    base_nl = J
    i_nl = {(j, k): base_nl + j * T + k for j in range(J) for k in range(T)}
    base_fl = base_nl + J * T
    i_fl = {(a, b, k): base_fl + (a * J + b) * T + k
            for a in range(J) for b in range(J) for k in range(T)}
    base_ls = base_fl + J * J * T
    i_ls = {(j, k): base_ls + j * T + k for j in range(J) for k in range(T)}
    nvar = base_ls + J * T

    c = np.zeros(nvar)
    for j in range(J):
        c[i_nb[j]] = buy_annual
    for (j, k), idx in i_nl.items():
        c[idx] = lease_week
    for (a, b, k), idx in i_fl.items():
        c[idx] = cpb + (transfer_cost if a != b else 0.0)
    for (j, k), idx in i_ls.items():
        c[idx] = cpl

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        lb.append(lo); ub.append(hi); r += 1

    kmin = unitcap.min()
    nmax = int(math.ceil(D.max() / max(kmin, 1e-6))) + 2

    for k in range(T):
        cap = unitcap[k]
        for j in range(J):
            # 需求平衡：Σ_a flow_{a,j,k} + lease_{j,k} = D[j,k]
            entries = [(i_fl[(a, j, k)], 1.0) for a in range(J)]
            entries.append((i_ls[(j, k)], 1.0))
            add(entries, D[j, k], D[j, k])
            # 租赁产能
            add([(i_ls[(j, k)], 1.0), (i_nl[(j, k)], -cap)], -np.inf, 0.0)
        for a in range(J):
            # 自有产能（站点 a 发出的所有运量 ≤ cap*nbuy_a）
            entries = [(i_fl[(a, b, k)], 1.0) for b in range(J)]
            entries.append((i_nb[a], -cap))
            add(entries, -np.inf, 0.0)
            # 独立模式：禁止 a->b (a≠b) 调拨
            if not sharing:
                for b in range(J):
                    if a != b:
                        add([(i_fl[(a, b, k)], 1.0)], -np.inf, 0.0)

    for j in range(J):
        add([(i_nb[j], 1.0)], -np.inf, nmax)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    integrality = np.zeros(nvar)
    for j in range(J):
        integrality[i_nb[j]] = 1
    vlb = np.zeros(nvar); vub = np.full(nvar, np.inf)
    for j in range(J):
        vub[i_nb[j]] = nmax

    res = milp(c=c, constraints=cons, integrality=integrality,
               bounds=Bounds(vlb, vub), options={"time_limit": p["time_limit"], "disp": False})
    if not res.success:
        return {"status": res.message, "objective": None}

    x = res.x
    nbuy = [int(round(x[i_nb[j]])) for j in range(J)]
    # 跨站运量
    transfer_vol = 0.0
    for (a, b, k), idx in i_fl.items():
        if a != b:
            transfer_vol += x[idx]
    owned_vol = sum(x[idx] for idx in i_fl.values())
    lease_vol = sum(x[idx] for idx in i_ls.values())
    demand_total = D.sum()
    fallback_total = excluded_demand * fallback_cost

    obj = float(res.fun) + fix_total + fallback_total
    return {
        "status": "Optimal",
        "objective": round(obj, 1),
        "variable_cost": round(float(res.fun), 1),
        "fixed_cost": round(fix_total, 1),
        "nbuy_per_depot": nbuy,
        "nbuy_total": int(sum(nbuy)),
        "owned_vol": round(owned_vol, 2),
        "lease_vol": round(lease_vol, 2),
        "transfer_vol": round(transfer_vol, 2),
        "demand_total": round(demand_total, 2),
        "buy_share": round(owned_vol / demand_total, 4) if demand_total > 0 else None,
        "excluded_demand": round(excluded_demand, 2),
        "excluded_weeks": excluded_weeks,
        "fallback_cost": round(fallback_total, 1),
        "lease_rate": p["lease_rate"],
    }


if __name__ == "__main__":
    import json
    print("lease_rate =", get_lease_rate())
    print(json.dumps(solve_network(sharing=True), ensure_ascii=False, indent=2))
