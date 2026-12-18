# -*- coding: utf-8 -*-
"""
E2b：需求情景"截断"与"均值守恒"两种口径对比（回应老师 Q1）。

对比两种情景生成：
  A. 现状口径（截断不归一）：D = max(0, D̄(1+σε))
  B. 均值守恒口径：截断后按周归一化，使每周跨情景均值 = 基准 D̄
输出：不同 σ 下 直购占比/等效机队/期望成本 两条曲线 + 每周均值偏差，供判断结论是否稳健。

输出到 experiments/results/E2b_mean_preserve_<时间戳>/
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "optimize"))
import twostage as ts
from _common import new_run, save_raw, save_summary, save_config, append_log

SIGMAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
N_SCEN = 40
SEED = 7

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def mean_bias(sigma):
    """给定 σ，情景跨周跨情景均值相对基准的平均偏差（%）。"""
    p, weeks, cap, D_mean, _, _ = ts.load_base({})
    base = np.array([D_mean[t] for t in weeks])
    Da = ts.make_scenarios(D_mean, weeks, sigma, N_SCEN, SEED, mean_preserve=False)
    Db = ts.make_scenarios(D_mean, weeks, sigma, N_SCEN, SEED, mean_preserve=True)
    ea = float((Da.mean(axis=0) - base).mean() / base.mean() * 100)
    eb = float((Db.mean(axis=0) - base).mean() / base.mean() * 100)
    return round(ea, 3), round(eb, 3)


def main():
    run_dir = new_run("E2b_mean_preserve")
    append_log(run_dir, f"E2b 截断 vs 均值守恒 σ={SIGMAS} S={N_SCEN} seed={SEED}")

    rows = []
    for sig in SIGMAS:
        ra = ts.solve({"sigma": sig, "n_scenarios": N_SCEN, "mean_preserve": False})
        rb = ts.solve({"sigma": sig, "n_scenarios": N_SCEN, "mean_preserve": True})
        ea, eb = mean_bias(sig)
        rows.append({
            "sigma": sig,
            "buy_share_trunc": ra["buy_share"], "nbuy_trunc": round(ra["nbuy_total"], 3),
            "objective_trunc": ra["objective"],
            "buy_share_mp": rb["buy_share"], "nbuy_mp": round(rb["nbuy_total"], 3),
            "objective_mp": rb["objective"],
            "mean_bias_trunc_pct": ea, "mean_bias_mp_pct": eb,
        })
        append_log(run_dir, f"σ={sig}: 截断 share={ra['buy_share']} bias={ea}% | "
                            f"均值守恒 share={rb['buy_share']} bias={eb}%")

    df = pd.DataFrame(rows)
    cols = list(df.columns)
    save_raw(run_dir, "raw.csv", rows, cols)
    save_summary(run_dir, "summary.csv", rows, cols)
    save_config(run_dir, {"SIGMAS": SIGMAS, "N_SCEN": N_SCEN, "SEED": SEED})

    # 对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax1.plot(df["sigma"], df["buy_share_trunc"], "o-", color="#ef4444", label="截断不归一（现状）")
    ax1.plot(df["sigma"], df["buy_share_mp"], "s--", color="#2563eb", label="均值守恒归一")
    ax1.set_xlabel("预测误差 σ"); ax1.set_ylabel("直购占比")
    ax1.set_title("直购占比-σ：两种情景口径对比"); ax1.legend(); ax1.grid(alpha=.3)

    ax2.plot(df["sigma"], df["mean_bias_trunc_pct"], "o-", color="#ef4444", label="截断不归一")
    ax2.plot(df["sigma"], df["mean_bias_mp_pct"], "s--", color="#2563eb", label="均值守恒归一")
    ax2.set_xlabel("预测误差 σ"); ax2.set_ylabel("情景均值相对基准偏差 (%)")
    ax2.set_title("情景均值偏差-σ：截断的下偏与归一的消除"); ax2.legend(); ax2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "E2b_compare.png"), dpi=150)
    plt.close(fig)

    append_log(run_dir, "E2b 完成")
    print(df[["sigma", "buy_share_trunc", "buy_share_mp", "nbuy_trunc", "nbuy_mp",
              "mean_bias_trunc_pct", "mean_bias_mp_pct"]].to_string(index=False))
    print(f"[OK] E2b 输出 -> {run_dir}")


if __name__ == "__main__":
    main()
