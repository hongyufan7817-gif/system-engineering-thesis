# -*- coding: utf-8 -*-
"""
学姐任务清单要求的实验运行框架（通用）。
每项实验必须输出：
  - 原始重复实验 CSV（raw）
  - 汇总统计 CSV（summary）
  - 参数配置文件（config.json）
  - 运行日志（run.log）
所有文件写入 experiments/results/<标签>_<时间戳>/ 目录，便于论文组直接制图。
"""
import os
import json
import csv
import datetime
import numpy as np
import pandas as pd

RES_ROOT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RES_ROOT, exist_ok=True)


def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def new_run(tag):
    """创建本次运行目录，返回目录路径。"""
    run_dir = os.path.join(RES_ROOT, f"{tag}_{_ts()}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_raw(run_dir, name, rows, columns):
    """保存原始重复实验数据（长表），每行一条复现记录。"""
    path = os.path.join(run_dir, name)
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_summary(run_dir, name, rows, columns):
    """保存汇总统计（均值/标准差/置信区间等）。"""
    path = os.path.join(run_dir, name)
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_config(run_dir, cfg):
    """保存本次实验的全部参数配置，用于复现。"""
    serializable = {}
    for k, v in cfg.items():
        if isinstance(v, (np.integer,)):
            serializable[k] = int(v)
        elif isinstance(v, (np.floating,)):
            serializable[k] = float(v)
        elif isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        else:
            serializable[k] = v
    path = os.path.join(run_dir, "config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    return path


def append_log(run_dir, msg):
    """追加运行日志。"""
    path = os.path.join(run_dir, "run.log")
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")
    print(f"[{stamp}] {msg}")


def mean_ci(values, confidence=0.95):
    """对重复实验结果计算均值、标准差、置信区间。"""
    arr = np.array(values, dtype=float)
    n = len(arr)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    # 简易正态置信区间（n 较大时可用；小样本建议用 t 分布）
    z = 1.96
    half = z * sd / np.sqrt(n) if n > 0 else 0.0
    return {"n": n, "mean": round(mu, 4), "std": round(sd, 4),
            "ci_low": round(mu - half, 4), "ci_high": round(mu + half, 4)}
