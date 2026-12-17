# -*- coding: utf-8 -*-
"""
E7 网络共享 + 5.2 跨站调拨成本敏感性。

E7：对比“各站独立配置”(sharing=False) 与“全网共享”(sharing=True, 自由调拨) 的年度成本。
5.2：在共享方案上逐步加入跨站调拨成本 τ（元/吨），观察共享优势何时减弱/消失。

输出：raw.csv / summary.csv / config.json / run.log
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "optimize"))
import network as net
from _common import new_run, save_raw, save_summary, save_config, append_log

TRANSFER_COSTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]  # 元/吨


def main():
    run_dir = new_run("E7_network_sharing")
    append_log(run_dir, "E7/5.2 网络共享与调拨成本；lease_rate=样本中位数，c_fix 年化")

    res_ind = net.solve_network(sharing=False)
    res_share = net.solve_network(sharing=True, transfer_cost=0.0)
    append_log(run_dir, f"独立: obj={res_ind['objective']} nbuy={res_ind['nbuy_total']} buy_share={res_ind['buy_share']}")
    append_log(run_dir, f"共享(τ=0): obj={res_share['objective']} nbuy={res_share['nbuy_total']} "
                        f"buy_share={res_share['buy_share']} transfer_vol={res_share['transfer_vol']}")

    saving = (res_ind["objective"] or 0) - (res_share["objective"] or 0)
    saving_pct = saving / res_ind["objective"] * 100 if res_ind["objective"] else 0

    raw = []
    raw.append({"scheme": "独立配置", "transfer_cost": None,
                "objective": res_ind["objective"], "nbuy_total": res_ind["nbuy_total"],
                "buy_share": res_ind["buy_share"], "transfer_vol": res_ind["transfer_vol"],
                "owned_vol": res_ind["owned_vol"], "lease_vol": res_ind["lease_vol"]})
    # 5.2：共享 + 逐级调拨成本
    tau_rows = []
    for tau in TRANSFER_COSTS:
        r = net.solve_network(sharing=True, transfer_cost=tau)
        tau_rows.append({"transfer_cost": tau, "objective": r["objective"],
                         "nbuy_total": r["nbuy_total"], "buy_share": r["buy_share"],
                         "transfer_vol": r["transfer_vol"],
                         "saving_vs_independent": round(res_ind["objective"] - r["objective"], 2),
                         "saving_pct": round((res_ind["objective"] - r["objective"]) / res_ind["objective"] * 100, 3)})
        raw.append({"scheme": f"共享τ={tau}", "transfer_cost": tau,
                    "objective": r["objective"], "nbuy_total": r["nbuy_total"],
                    "buy_share": r["buy_share"], "transfer_vol": r["transfer_vol"],
                    "owned_vol": r["owned_vol"], "lease_vol": r["lease_vol"]})
        append_log(run_dir, f"共享 τ={tau}: obj={r['objective']} saving={r['objective'] and round(res_ind['objective']-r['objective'],2)}")

    save_raw(run_dir, "raw.csv", raw,
             ["scheme", "transfer_cost", "objective", "nbuy_total", "buy_share",
              "transfer_vol", "owned_vol", "lease_vol"])

    # 找共享优势消失的阈值（saving<=0 时的最小 τ）
    break_tau = None
    for row in sorted(tau_rows, key=lambda x: x["transfer_cost"]):
        if row["saving_vs_independent"] <= 0:
            break_tau = row["transfer_cost"]; break

    summ = [
        {"item": "独立配置年度成本", "value": res_ind["objective"]},
        {"item": "共享(τ=0)年度成本", "value": res_share["objective"]},
        {"item": "共享节省(元)", "value": round(saving, 2)},
        {"item": "共享节省(%)", "value": round(saving_pct, 3)},
        {"item": "共享优势消失的调拨成本阈值(元/吨)", "value": break_tau,
         "note": "None 表示测试范围内始终有优势"},
        {"item": "独立配置购置总架数", "value": res_ind["nbuy_total"]},
        {"item": "共享(τ=0)购置总架数", "value": res_share["nbuy_total"]},
    ]
    save_summary(run_dir, "summary.csv", summ, ["item", "value", "note"])
    # 5.2 明细
    save_summary(run_dir, "transfer_sensitivity.csv", tau_rows,
                 ["transfer_cost", "objective", "nbuy_total", "buy_share",
                  "transfer_vol", "saving_vs_independent", "saving_pct"])
    save_config(run_dir, {"TRANSFER_COSTS": TRANSFER_COSTS, "lease_rate": res_ind["lease_rate"],
                          "c_fix_annualized": True})
    append_log(run_dir, f"共享节省={saving:.2f} ({saving_pct:.3f}%)，调拨阈值τ={break_tau}")

    print(f"独立 obj={res_ind['objective']} 共享(τ=0) obj={res_share['objective']} 节省={saving:.2f}({saving_pct:.3f}%) 阈值τ={break_tau}")
    print(pd.DataFrame(tau_rows).to_string(index=False))
    print(f"[OK] E7 输出 -> {run_dir}")


if __name__ == "__main__":
    main()
