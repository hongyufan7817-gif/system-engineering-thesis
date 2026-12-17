# -*- coding: utf-8 -*-
"""
统一标定口径（供 model.py / twostage.py / network.py 引用）。
由学姐拍板：
  - 租赁利率取已核实样本中位数（data/processed/lease_rates.csv，usable=1）；
  - 开点固定成本 c_fix 按年化资本成本计入年度目标：
        c_fix_annual = c_fix * r / (1 - (1+r)^{-life_fix})
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(BASE, "data", "processed")

_C_FIX_LIFE = 10  # 年折旧年限（情景假设，需注明来源）


def get_lease_rate():
    """已核实租赁样本中位数（小数形式，如 0.0561）；不可读取时回退 0.0411。"""
    try:
        df = pd.read_csv(os.path.join(PROC, "lease_rates.csv"))
        use = df[(df["usable"] == 1) & df["rate_point_pct"].notna()]
        if len(use) > 0:
            return float(use["rate_point_pct"].median()) / 100.0
    except Exception:
        pass
    return 0.0411


def annualized_cfix(c_fix, r, life=_C_FIX_LIFE):
    """一次性固定成本的年化资本成本。r<=0 时按直线折旧兜底。"""
    if r <= 0:
        return c_fix / life
    return c_fix * r / (1.0 - (1.0 + r) ** (-life))


if __name__ == "__main__":
    print("lease_rate:", get_lease_rate())
    print("annualized cfix(200000):", annualized_cfix(200000.0, get_lease_rate()))
