# -*- coding: utf-8 -*-
"""
E9：确定性规划 vs 两阶段随机规划 vs 完全信息基准（VSS / EVPI）。

三种方案：
  1. 确定性规划（EV）：以需求均值为单情景求解，得到确定购置规模 N_det；
  2. 两阶段随机规划（WS/RP分母）：先购后租，购买一次性决定，租赁随情景调整；
  3. 完全信息基准（RP/待见）：每情景知晓真实需求后独立求解（买+租均可随情景），再取期望。

计算：
  WS  = 两阶段随机规划期望总成本（最优）
  RP  = 完全信息基准期望成本（逐情景最优取平均）——理论上限，不可执行
  EEV = 确定性方案 N_det 在随机情景下的期望总成本（固定 N_det，仅优化租赁/服务）
  VSS = EEV - WS（随机规划相对确定性规划的增量价值）
  EVPI = RP - WS（完全信息相对随机规划的理论增量）

所有结果写入 experiments/results/E9_<时间戳>/：raw.csv / summary.csv / config.json / run.log
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "optimize"))
import twostage as ts
from _common import new_run, save_raw, save_summary, save_config, append_log, mean_ci
from _calib import annualized_cfix

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data", "processed")


def annual_params(p):
    buy_annual = p["c_fleet"] / p["life"] + p["maint_buy"]
    lease_week = p["c_fleet"] * ts.lease_annual_factor(p["lease_rate"], p["life"]) / 52.0
    cpb = p["c_op_buy"] / p["q"]
    cpl = p["c_op_lease"] / p["q"]
    return buy_annual, lease_week, cpb, cpl


def full_milp_one_scenario(D_vec, weeks, cap, buy_annual, lease_week, cpb, cpl, n_depots_fix_cost=0.0):
    """单情景完全信息最优（买+租均知晓该情景需求）。返回 (cost, nbuy)."""
    T = len(weeks)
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
    nmax = int(np.ceil(D_vec.max() / min(cap.values()))) + 2
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        lb.append(lo); ub.append(hi); r += 1

    for k, t in enumerate(weeks):
        dt = D_vec[k]
        add([(i_sb[t], 1.0), (i_nb, -cap[t])], -np.inf, 0.0)
        add([(i_sb[t], 1.0)], -np.inf, dt)
        add([(i_sb[t], 1.0), (i_sl[t], 1.0)], dt, dt)
        add([(i_sl[t], 1.0), (i_nl[t], -cap[t])], -np.inf, 0.0)
    add([(i_nb, 1.0)], -np.inf, nmax)
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    integrality = np.zeros(nvar); integrality[i_nb] = 1
    vlb = np.zeros(nvar); vub = np.full(nvar, np.inf); vub[i_nb] = nmax
    res = milp(c=c, constraints=cons, integrality=integrality,
               bounds=Bounds(vlb, vub), options={"time_limit": 60, "disp": False})
    if not res.success:
        return None, None
    x = res.x
    return float(res.fun) + n_depots_fix_cost, float(x[i_nb])


def second_stage_given_buy(D_mat, weeks, cap, nbuy_fixed, lease_week, cpb, cpl):
    """固定购置 nbuy_fixed，优化各情景租赁+服务，返回期望变动成本。"""
    S, T = D_mat.shape
    # 变量：N_lease_{s,t} | S_buy_{s,t} | S_lease_{s,t}
    base_nl = 0
    i_nl = {(s, k): base_nl + s * T + k for s in range(S) for k in range(T)}
    base_sb = S * T
    i_sb = {(s, k): base_sb + s * T + k for s in range(S) for k in range(T)}
    base_sl = base_sb + S * T
    i_sl = {(s, k): base_sl + s * T + k for s in range(S) for k in range(T)}
    nvar = 3 * S * T
    c = np.zeros(nvar)
    w = 1.0 / S
    for s in range(S):
        for k in range(T):
            c[i_nl[s, k]] = w * lease_week
            c[i_sb[s, k]] = w * cpb
            c[i_sl[s, k]] = w * cpl
    nmax = int(np.ceil(D_mat.max() / min(cap.values()))) + 2
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        lb.append(lo); ub.append(hi); r += 1

    for s in range(S):
        for k, t in enumerate(weeks):
            dt = D_mat[s, k]
            add([(i_sb[s, k], 1.0)], -np.inf, cap[t] * nbuy_fixed)      # S_buy <= cap*nbuy
            add([(i_sb[s, k], 1.0)], -np.inf, dt)                        # S_buy <= demand
            add([(i_sb[s, k], 1.0), (i_sl[s, k], 1.0)], dt, dt)         # balance
            add([(i_sl[s, k], 1.0), (i_nl[s, k], -cap[t])], -np.inf, 0) # S_lease <= cap*N_lease
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cons = LinearConstraint(A, np.array(lb), np.array(ub))
    vlb = np.zeros(nvar); vub = np.full(nvar, np.inf)
    res = milp(c=c, constraints=cons, integrality=np.zeros(nvar),
               bounds=Bounds(vlb, vub), options={"time_limit": 120, "disp": False})
    if not res.success:
        return None
    return float(res.fun)


def main():
    p = dict(ts.PARAMS)
    p.update({"sigma": 0.15, "n_scenarios": 30, "seed": 7, "time_limit": 120,
              "fleet_integer": True, "demand_scale": 1.0})
    sigma = p["sigma"]; S = p["n_scenarios"]; seed = p["seed"]

    p_load, weeks, cap, D_mean, n_depots, layout = ts.load_base(p)
    D_mean_arr = np.array([D_mean[t] for t in weeks])
    buy_annual, lease_week, cpb, cpl = annual_params(p_load)
    cfix_annual = annualized_cfix(p_load["c_fix"], p_load["lease_rate"], p_load.get("c_fix_life", 10))
    FIX = cfix_annual * n_depots

    run_dir = new_run("E9")
    append_log(run_dir, f"E9 开始 sigma={sigma} S={S} seed={seed}")

    # 1) 确定性规划（单情景均值）
    D_det = D_mean_arr.reshape(1, -1)
    res_det = ts.solve(p_load, scenarios=D_det)
    N_det = res_det["nbuy_total"]
    cost_det_mean = res_det["objective"]
    append_log(run_dir, f"确定性 N_det={N_det}, 单情景均值成本={cost_det_mean:.1f}")

    # 2) 两阶段随机规划 WS
    res_ws = ts.solve(p_load, sigma=sigma)
    WS = res_ws["objective"]
    N_stoch = res_ws["nbuy_total"]
    append_log(run_dir, f"两阶段 WS={WS:.1f}, N_stoch={N_stoch}")

    # 3) 完全信息基准 RP（逐情景独立最优，再取期望）
    D_scen = ts.make_scenarios(D_mean, weeks, sigma, S, seed)
    rp_costs = []
    rp_nbuys = []
    for s in range(S):
        cost, nb = full_milp_one_scenario(D_scen[s], weeks, cap, buy_annual,
                                          lease_week, cpb, cpl, FIX)
        rp_costs.append(cost); rp_nbuys.append(nb)
    RP = float(np.mean(rp_costs))
    append_log(run_dir, f"完全信息 RP={RP:.1f}, 情景购置规模={rp_nbuys}")

    # 4) EEV：用确定性 N_det 在随机情景下评估（固定买，优化租赁/服务）
    buy_cost_det = buy_annual * N_det
    recourse_avg = second_stage_given_buy(D_scen, weeks, cap, N_det, lease_week, cpb, cpl)
    EEV = buy_cost_det + recourse_avg + FIX
    append_log(run_dir, f"EEV(N_det={N_det})={EEV:.1f} (买={buy_cost_det:.1f}, 租赁服务期望={recourse_avg:.1f})")

    VSS = EEV - WS
    EVPI = RP - WS

    raw = []
    for s in range(S):
        raw.append({"scenario": s, "rp_cost": round(rp_costs[s], 2),
                    "rp_nbuy": rp_nbuys[s]})
    save_raw(run_dir, "raw_scenario.csv", raw,
             ["scenario", "rp_cost", "rp_nbuy"])

    summary = [
        {"item": "N_det (确定性购置规模)", "value": N_det, "note": "以需求均值单情景求解"},
        {"item": "N_stoch (两阶段随机购置规模)", "value": N_stoch, "note": "期望成本最优"},
        {"item": "WS (两阶段期望总成本)", "value": round(WS, 2), "note": "随机规划最优值"},
        {"item": "RP (完全信息基准期望成本)", "value": round(RP, 2), "note": "逐情景最优取平均，理论上限"},
        {"item": "EEV (确定性方案在随机情景下期望成本)", "value": round(EEV, 2),
         "note": f"固定 N_det={N_det}，仅优化租赁与服务"},
        {"item": "VSS = EEV - WS", "value": round(VSS, 2), "note": "随机规划相对确定性规划的增量价值"},
        {"item": "EVPI = RP - WS", "value": round(EVPI, 2), "note": "完全信息相对随机规划的理论增量"},
        {"item": "RP-WS 占 RP 比例", "value": round(EVPI / RP * 100, 2) if RP else 0,
         "note": "百分比"},
    ]
    save_summary(run_dir, "summary.csv", summary, ["item", "value", "note"])
    save_config(run_dir, p_load)
    append_log(run_dir, f"VSS={VSS:.2f}  EVPI={EVPI:.2f}  完成")

    print(f"WS={WS:.2f}  RP={RP:.2f}  EEV={EEV:.2f}  VSS={VSS:.2f}  EVPI={EVPI:.2f}")
    print(f"[OK] E9 输出 -> {run_dir}")


if __name__ == "__main__":
    main()
