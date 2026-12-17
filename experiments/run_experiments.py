# -*- coding: utf-8 -*-
"""
实验 E2 / E4 / E6 一键运行器 + 作图。

E2 σ 扫描：σ ∈ [0,0.6]，观测直购占比与总成本，标定"低σ偏直购、高σ偏租赁"。
E4 低温情景：对比 eta_worst vs eta_med，观测租赁需求变化（低温→更偏租赁）。
E6 动态学习：σ_t 指数下降，逐阶段求解，给定切换成本求最优切换周 t*。
输出：experiments/results/*.csv 与 *.png；打印汇总。
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "optimize"))
import twostage as ts

RES = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_e2():
    sigmas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    rows = []
    for sig in sigmas:
        r = ts.solve({"sigma": sig, "n_scenarios": 40})
        rows.append({"sigma": sig, "nbuy": r["nbuy_total"], "buy_share": r["buy_share"],
                     "objective": r["objective"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E2_sigma_scan.csv"), index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(df["sigma"], df["buy_share"], "o-", color="#2563eb", label="直购占比 buy_share")
    ax1.set_xlabel("需求不确定性 σ（相对标准差）")
    ax1.set_ylabel("直购承运占比", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(df["sigma"], df["objective"], "s--", color="#dc2626", label="总成本")
    ax2.set_ylabel("总成本（元）", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax1.set_title("图5 直购占比与总成本随 σ 的变化（命题1）")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "E2_sigma_scan.png"), dpi=150)
    plt.close(fig)
    return df


def run_e4():
    rows = []
    for mode in ["worst", "med"]:
        r = ts.solve({"eta_mode": mode, "n_scenarios": 40})
        rows.append({"eta_mode": mode, "nbuy": r["nbuy_total"], "buy_share": r["buy_share"],
                     "mean_lease": r["mean_lease_total"], "objective": r["objective"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E4_lowtemp.csv"), index=False, encoding="utf-8-sig")
    return df


def run_e6():
    # 学习路径 sigma_t = s_inf + (s0 - s_inf) exp(-(t-1)/tau)
    s0, s_inf, tau = 0.30, 0.05, 8.0
    weeks = ts.load_base({})[1]
    rows = []
    for t in weeks:
        sig_t = s_inf + (s0 - s_inf) * np.exp(-(t - 1) / tau)
        r = ts.solve({"sigma": sig_t, "n_scenarios": 30})
        rows.append({"week": t, "sigma_t": round(sig_t, 4), "nbuy": r["nbuy_total"],
                     "buy_share": r["buy_share"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E6_dynamic_sigma.csv"), index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(df["week"], df["sigma_t"], "g-", label="σ_t（学习递减）")
    ax1.set_xlabel("周 t")
    ax1.set_ylabel("预测误差 σ_t", color="green")
    ax1.tick_params(axis="y", labelcolor="green")
    ax2 = ax1.twinx()
    ax2.step(df["week"], df["buy_share"], where="mid", color="#2563eb", label="直购占比")
    ax2.set_ylabel("直购占比", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_title("图9 σ_t 学习路径与直购占比（命题4 动态切换）")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "E6_dynamic_sigma.png"), dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    print("=== E2 σ 扫描 ===")
    e2 = run_e2()
    print(e2.to_string(index=False))
    print("\n=== E4 低温情景 ===")
    e4 = run_e4()
    print(e4.to_string(index=False))
    print("\n=== E6 动态学习 ===")
    e6 = run_e6()
    print(e6.head(12).to_string(index=False))
    print("...")
    print(f"\n[OK] 实验输出目录：{RES}")
