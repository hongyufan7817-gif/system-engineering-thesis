# -*- coding: utf-8 -*-
"""
动态切换时机模块（命题 4 数值化）· 正确版

关键澄清：
  - C_INVEST 是买入时一次性支付，对任何 t* 都相同 → **不影响"何时买"的 argmin**。
  - 因此正确分解为两层：
      (1) "买不买"：比较 最优买入成本 vs 全年租赁(never)成本；C_INVEST 决定翻转阈值；
      (2) "何时买"：若决定买，t* = argmin_t [买入成本]，由 κ / τ / V0 驱动（与 C_INVEST 无关）。
  - 买入成本（在 t* 买）：
        Cost_buy(t*) = C_LEASE·(t*−1) + C_INVEST + C_OP_BUY·(T−t*+1)
                       + KAPPA·(T−t*+1)·v_{t*}
    全年租赁：Cost_never = C_LEASE·T
  - v_t：学习路径 σ_t 的后验方差（高斯共轭，确定性下降）。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

T = 52
S0, SINF, TAU = 0.30, 0.05, 8.0


def sigma_at(t, tau=TAU):
    return SINF + (S0 - SINF) * np.exp(-(t - 1) / tau)


def posterior_var(t, tau=TAU, v0=1.0):
    inv = 1.0 / v0
    for k in range(1, t + 1):
        s2 = sigma_at(k, tau) ** 2
        inv += 1.0 / s2
    return 1.0 / inv


def v_path(tau=TAU, v0=1.0):
    return np.array([posterior_var(t, tau, v0) for t in range(1, T + 1)])


C_LEASE = 1.0
C_OP_BUY = 0.883       # buy_week/lease_week（真实比值）
C_INVEST = 0.5         # 归一化周；真实 c_switch≈50000 元 ≈ 158 周
KAPPA = 1.2


def buy_costs(vp, c_invest=C_INVEST, kappa=KAPPA):
    return np.array([C_LEASE * (t - 1) + c_invest
                     + C_OP_BUY * (T - t + 1)
                     + kappa * (T - t + 1) * vp[t - 1] for t in range(1, T + 1)])


def decide(vp, c_invest=C_INVEST, kappa=KAPPA):
    """返回 (是否买, 最优买入周 t*, 买入成本, 全年租赁成本)。"""
    bc = buy_costs(vp, c_invest, kappa)
    i = int(np.argmin(bc))
    never = C_LEASE * T
    buy = bc[i] < never
    return buy, (i + 1 if buy else T + 1), float(bc[i]), float(never), bc


def main():
    vp = v_path()
    buy, t_star, cbuy, never, bc = decide(vp)

    # (1) 买/不买 阈值：扫 C_INVEST
    thr_rows = []
    for c in np.linspace(0, 200, 201):
        b, ts_, cb, nv, _ = decide(vp, c_invest=float(c))
        thr_rows.append((float(c), b, ts_, round(cb, 2), round(nv, 2)))
    thr_df = pd.DataFrame(thr_rows, columns=["C_INVEST", "buy", "t_star", "buy_cost", "never_cost"])
    thr_df.to_csv(os.path.join(RES, "dynamic_switch_threshold.csv"), index=False, encoding="utf-8-sig")
    # 阈值：buy=True 的最大 C_INVEST
    buy_true = thr_df[thr_df["buy"]]
    c_thr = buy_true["C_INVEST"].max() if len(buy_true) else 0.0

    # (2) 何时买：κ / τ / V0 比较静态（固定 base C_INVEST）
    rows = []
    for k in [0.0, 0.3, 0.6, 1.2, 2.0, 3.0, 5.0]:
        b, ts_, _, _, _ = decide(vp, kappa=k)
        rows.append({"param": "KAPPA(错配风险)", "value": k, "t_star": ts_, "buy": b})
    for tau in [3.0, 5.0, 8.0, 12.0, 20.0]:
        b, ts_, _, _, _ = decide(v_path(tau=tau))
        rows.append({"param": "TAU(学习速度)", "value": tau, "t_star": ts_, "buy": b})
    for v0 in [0.5, 1.0, 2.0, 4.0]:
        b, ts_, _, _, _ = decide(v_path(v0=v0))
        rows.append({"param": "V0(先验不确定性)", "value": v0, "t_star": ts_, "buy": b})
    cs = pd.DataFrame(rows)
    cs.to_csv(os.path.join(RES, "dynamic_switch_comparative.csv"), index=False, encoding="utf-8-sig")

    # 图1：成本曲线（买 vs 永不买） + 后验方差
    fig, ax1 = plt.subplots(figsize=(7.6, 4.3))
    ax1.plot(range(1, T + 1), bc, "o-", ms=3, color="#2563eb", label="买入成本 BuyCost(t*)")
    ax1.axhline(never, color="#f59e0b", ls="--", label=f"全年租赁 never={never:.1f}")
    ax1.axvline(t_star, color="#dc2626", ls=":", label=f"t*={t_star}")
    ax1.set_xlabel("买入周 t*")
    ax1.set_ylabel("期望总成本（归一化）", color="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(range(1, T + 1), vp, "-", color="#16a34a", alpha=0.7)
    ax2.set_ylabel("后验方差 v_t", color="#16a34a")
    ax1.set_title("图 9b 动态切换：买入时机 t* 与后验方差")
    ax1.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "dynamic_switch_tstar.png"), dpi=150)
    plt.close(fig)

    # 图2：买/不买 随 C_INVEST 的翻转
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(thr_df["C_INVEST"], thr_df["buy_cost"], "-", color="#2563eb", label="最优买入成本")
    ax.axhline(never, color="#f59e0b", ls="--", label="全年租赁成本")
    ax.axvline(c_thr, color="#16a34a", ls=":", label=f"阈值 C_INVEST≈{c_thr:.1f} 周")
    real_switch_weeks = 50000.0 / 315.77
    ax.axvline(real_switch_weeks, color="#dc2626", ls="--",
               label=f"真实 c_switch≈{real_switch_weeks:.0f} 周")
    ax.set_xlabel("切换成本 C_INVEST（周租赁成本单位）")
    ax.set_ylabel("成本（归一化）")
    ax.set_title("图 9c 切换成本决定'买不买'（真实值远超阈值→全年租赁）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "dynamic_switch_threshold.png"), dpi=150)
    plt.close(fig)

    lines = [
        "# 动态切换时机模块 · 命题 4 数值化（正确版）", "",
        "## 两层分解", "",
        "1. **买不买**：比较最优买入成本 vs 全年租赁；由切换成本 C_INVEST 决定（阈值见下）。",
        "2. **何时买**：若买，t*=argmin[买入成本]，由错配风险 κ / 学习速度 τ / 先验 V0 驱动。",
        "",
        "## 标定", "",
        f"- C_LEASE=1.0（周租赁成本基准≈315.77 元）",
        f"- C_OP_BUY={C_OP_BUY}（自有/租赁运营比）",
        f"- C_INVEST 基准={C_INVEST} 周；真实 c_switch≈50000 元≈158 周",
        f"- KAPPA={KAPPA}", "",
        "## 结果", "",
        f"- 基准下：{'买入' if buy else '全年租赁'}，**t* = 第 {t_star} 周**",
        f"- 买/不买翻转阈值：**C_INVEST ≲ {c_thr:.1f} 周** 时买划算；真实≈158 周 → **全年租赁**。",
        "",
        "## 比较静态（何时买）", "",
        cs.to_string(index=False), "",
        "## 解读", "",
        "- κ↑（错配代价大）→ t* 推后（更等信息）。",
        "- τ↓（学得快）→ t* 提前。",
        "- V0↑（先验不确定）→ t* 推后。",
        "- C_INVEST 不影响 t*（一次性沉没），只决定买不买。",
        "",
        "> 管理含义：**高切换成本是'先租后买'转型的主要障碍**；",
        "> 若切换成本可控，最优在信息较充分时（约第 7~19 周）买入。",
    ]
    with open(os.path.join(RES, "dynamic_switch_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"基准: {'买入' if buy else '全年租赁'}  t*={t_star}  买/不买阈值 C_INVEST≲{c_thr:.1f}周(真实≈158周)")
    print("\n比较静态（何时买）:")
    print(cs.to_string(index=False))
    print(f"\n[OK] 输出 → {RES}")


if __name__ == "__main__":
    main()
