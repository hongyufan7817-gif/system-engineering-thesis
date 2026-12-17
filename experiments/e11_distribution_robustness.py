# -*- coding: utf-8 -*-
"""
E11：需求分布形式稳健性实验（对数正态 vs Gamma）。

在相同周均值 D_mean 与变异系数 CV=σ 下，分别用对数正态与 Gamma 生成需求情景，
采用**共同随机数**（同一组均匀随机数 u 经两种分布的分位数函数映射），
保持其他参数不变，比较购租结论的一致性。

输出：raw.csv / summary.csv / config.json / run.log
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import lognorm, gamma as gamma_dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "optimize"))
import twostage as ts
from _common import new_run, save_raw, save_summary, save_config, append_log

SIGMA = 0.15
N_SCEN = 30
SEED = 2026


def gen_scenarios(D_mean_arr, sigma, S, seed):
    """同一组 u 分别映射到 lognormal 与 Gamma，构造共同随机数情景。"""
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-6, 1 - 1e-6, size=(S, len(D_mean_arr)))  # 共同随机数
    cv = sigma
    ln_s2 = np.log(1 + cv ** 2)
    ln_mu = np.log(D_mean_arr) - ln_s2 / 2.0
    gam_k = 1.0 / cv ** 2
    gam_theta = D_mean_arr * cv ** 2

    D_ln = np.zeros((S, len(D_mean_arr)))
    D_gam = np.zeros((S, len(D_mean_arr)))
    for k in range(len(D_mean_arr)):
        # lognorm(s=sigma, scale=exp(mu)) 的 ppf
        D_ln[:, k] = lognorm.ppf(u[:, k], s=np.sqrt(ln_s2), scale=np.exp(ln_mu[k]))
        D_gam[:, k] = gamma_dist.ppf(u[:, k], a=gam_k, scale=gam_theta[k])
    return D_ln, D_gam


def main():
    p = dict(ts.PARAMS)
    p.update({"sigma": SIGMA, "n_scenarios": N_SCEN, "seed": SEED,
              "fleet_integer": False})
    p_load, weeks, cap, D_mean, n_depots, layout = ts.load_base(p)
    D_mean_arr = np.array([D_mean[t] for t in weeks])

    run_dir = new_run("E11")
    append_log(run_dir, f"E11 分布稳健性 sigma={SIGMA} S={N_SCEN} seed={SEED}（共同随机数）")

    D_ln, D_gam = gen_scenarios(D_mean_arr, SIGMA, N_SCEN, SEED)
    append_log(run_dir, f"lognormal 均值={D_ln.mean():.3f} CV={D_ln.std()/D_ln.mean():.3f}; "
                        f"gamma 均值={D_gam.mean():.3f} CV={D_gam.std()/D_gam.mean():.3f}")

    res_ln = ts.solve(p_load, scenarios=D_ln)
    res_gam = ts.solve(p_load, scenarios=D_gam)
    append_log(run_dir, f"lognormal: nbuy={res_ln['nbuy_total']} share={res_ln['buy_share']} obj={res_ln['objective']}")
    append_log(run_dir, f"gamma:     nbuy={res_gam['nbuy_total']} share={res_gam['buy_share']} obj={res_gam['objective']}")

    raw = [
        {"dist": "lognormal", "nbuy": res_ln["nbuy_total"], "buy_share": res_ln["buy_share"],
         "mean_lease": res_ln["mean_lease_total"], "max_lease": res_ln["max_lease_total"],
         "objective": res_ln["objective"]},
        {"dist": "gamma", "nbuy": res_gam["nbuy_total"], "buy_share": res_gam["buy_share"],
         "mean_lease": res_gam["mean_lease_total"], "max_lease": res_gam["max_lease_total"],
         "objective": res_gam["objective"]},
    ]
    save_raw(run_dir, "raw.csv", raw,
             ["dist", "nbuy", "buy_share", "mean_lease", "max_lease", "objective"])

    diff_share = abs(res_ln["buy_share"] - res_gam["buy_share"])
    diff_obj_pct = abs(res_ln["objective"] - res_gam["objective"]) / res_gam["objective"] * 100
    summ = [
        {"metric": "nbuy_log", "value": res_ln["nbuy_total"]},
        {"metric": "nbuy_gam", "value": res_gam["nbuy_total"]},
        {"metric": "buy_share_log", "value": res_ln["buy_share"]},
        {"metric": "buy_share_gam", "value": res_gam["buy_share"]},
        {"metric": "buy_share_abs_diff", "value": round(diff_share, 4)},
        {"metric": "objective_log", "value": res_ln["objective"]},
        {"metric": "objective_gam", "value": res_gam["objective"]},
        {"metric": "objective_diff_pct", "value": round(diff_obj_pct, 2)},
        {"metric": "conclusion_consistent",
         "value": int(diff_share < 0.05), "note": "直购占比差<5%视为一致"},
    ]
    save_summary(run_dir, "summary.csv", summ, ["metric", "value", "note"])
    save_config(run_dir, {"SIGMA": SIGMA, "N_SCEN": N_SCEN, "SEED": SEED,
                          "distributions": ["lognormal", "gamma"], "CRN": True})
    append_log(run_dir, "E11 完成")

    print(f"lognormal: nbuy={res_ln['nbuy_total']} share={res_ln['buy_share']} obj={res_ln['objective']}")
    print(f"gamma:     nbuy={res_gam['nbuy_total']} share={res_gam['buy_share']} obj={res_gam['objective']}")
    print(f"直购占比差={diff_share:.4f}  成本差={diff_obj_pct:.2f}%")
    print(f"[OK] E11 输出 -> {run_dir}")


if __name__ == "__main__":
    main()
