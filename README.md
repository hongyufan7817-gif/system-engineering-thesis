# AgriWing：农资无人机配送投资与融资决策（AI 信息能力驱动）

## 项目简介

**AI 信息能力驱动的农资无人机配送网络投资与融资决策——以低温续航不确定的东北农资配送场景为例**

本系统研究在低温续航不确定的东北农资配送场景下，企业如何利用 AI 预测需求降低不确定性 σ，并据此做出“直购 vs 融资租赁”的网络投资与融资决策。本项目包含：

- 双层不确定性建模（低温续航环境层 + 需求预测信息层）
- 直购/租赁“灵活性期权”结构与可证命题（σ 越小越倾向直购）
- 动态学习下的先租后买切换时机 t*
- 确定性 vs 两阶段随机规划对比（VSS / EVPI）
- 租赁整数化与全网共享敏感性

**投稿目标**：《系统工程学报》“AI 与大数据驱动的新商业模式与供应链系统工程”专辑（2026-12-30 投稿）。

---

## 核心代码（部分）

| 文件 | 用途 |
| --- | --- |
| `src/optimize/_calib.py` | 统一口径：租赁利率取已核实样本中位数；开点固定成本按年化资本成本 |
| `src/optimize/model.py` | 基准融资 MILP（确定性）：选址 + 机队 + 分配 + 融资 |
| `src/optimize/twostage.py` | 两阶段随机规划（主求解器）：一阶段买，二阶段逐情景租 |
| `src/optimize/network.py` | 多站点网络共享 + 跨站调拨成本 + 低温适配筛查（E7/E8/5.2） |
| `experiments/e9_vss_evpi.py` | VSS / EVPI：随机规划相对确定性规划的增量价值 |
| `experiments/e11_distribution_robustness.py` | 需求分布稳健性（对数正态 vs Gamma，共同随机数） |
| `experiments/e7_network_sharing.py` | 全网共享 vs 各站独立 + 调拨成本敏感性 |
| `experiments/dynamic_switch.py` | 动态切换时机 t*（先租后买）与切换成本阈值 |

> 本仓库仅含**核心代码与数据样例**，完整数据与全部实验记录另行存档。合成数据标注为 `synthetic=true`，不得冒充真实农资订单。

---

## 数据样例（部分，均为处理后）

| 文件 | 类型 | 说明 |
| --- | --- | --- |
| `data/processed/synthetic/synthetic_layout.csv` | 合成 | 50 需求点 / 8 起降点布局（服务半径 2 km） |
| `data/processed/synthetic/synthetic_demand_truth.csv` | 合成 | 需求真值样例（仅第 0 号情景，完整共 30 情景） |
| `data/processed/uncertainty/demand_point_weekly_stats.csv` | 合成 | 需求点-周统计（用于模型输入） |
| `data/processed/uncertainty/eta_bounds_by_week.csv` | 真实 | 周度电池续航效率 η 的 min/med/best（GSOD 多年气象） |
| `data/processed/uncertainty/no_ai_box.csv` | 合成 | 无 AI 基准盒式不确定集（历史 min-max） |
| `data/processed/lease_rates.csv` | 真实（可核实） | 6 条融资租赁年利率样本（中位≈5.6%） |
| `data/processed/scale_anchor.csv` | 真实锚定 | 服务区尺度标定（化肥强度×覆盖面积） |
| `data/processed/temperature_weekly.csv` | 真实 | 东北三站 2022-2025 逐周气温；长春用 NOAA GSOD 541610（龙嘉）主源（原始样例见 `data/raw_samples/gsod_changchun/`），缺测由 GHCN 补齐，详见 `CHANGELOG.md` |

> 真实数据来源详见各文件头部注释与 `calibration_参数核验表.csv`（随主项目提供）。

---

## 快速开始

```bash
# 项目根目录
cd github_export   # 或项目根目录

# 依赖
pip install -r requirements.txt

# 基准 MILP（确定性）
python src/optimize/model.py

# 两阶段随机规划
python src/optimize/twostage.py

# 全网共享 vs 独立配置（E7）
python experiments/e7_network_sharing.py

# 确定性 vs 随机规划（E9，VSS/EVPI）
python experiments/e9_vss_evpi.py

# 动态切换时机 t*（E6）
python experiments/dynamic_switch.py

# 需求分布稳健性（E11，对数正态 vs Gamma）
python experiments/e11_distribution_robustness.py
```

所有脚本自动读取 `data/processed/`，结果写入 `experiments/results/`。

---

## 主要结论（供论文引用）

| 结论 | 数值证据 |
| --- | --- |
| σ↑ → 更偏租赁 | 直购占比在 σ≈0.2 后单调下降（命题 1） |
| 信息价值 VoI | 有 AI vs 无 AI，成本降幅约 1100 元（命题 2） |
| 低温→更偏租赁 | 低温保守情境租赁占比更高（命题 3） |
| 先租后买 t* | 若买，t*≈第 7 周；切换成本≲5周时直购划算，真实切换成本（≈5万元/次）下倾向全程租赁（命题 4） |
| 两阶段 vs 确定性 | VSS≈EVPI≈0：该场景下最优购置架数对不确定性不敏感（E9） |
| 分布稳健性 | 对数正态 vs Gamma，直购占比差 <0.1%（E11） |
| 全网共享 | 比独立配置省约 0.63%，调拨成本≤10元/吨不消失共享优势（E7） |

> 完整实验结果与原始 CSV 见对应 `experiments/results/*/` 目录；论文绘图数据可直接由 CSV 生成。

---

## 待补项（投稿前需完成）

见 `02_待补清单与责任分工.md`（随主项目提供）。主要包括：
1. 租赁样本从 6 条补齐至 25 条并标注公告链接；
2. 品类单价引证（来源+日期）；
3. c_fix 口径（一次性建设 vs 年化资本）与租赁利率基准取值拍板；
4. 若取得真实农资订单序列，可开展真实预测-优化衔接（当前 σ 为外生情景参数）。

---

## 许可证

本项目采用 [MIT License](LICENSE) 开源。数据部分为研究所用，其中真实数据请勿未经授权外传。

---

## 联系

项目主页：https://github.com/hongyufan7817-gif/system-engineering-thesis

---

**免责声明**：本模型为学术研究使用，参数部分来自公开文献与市场公开报道，结论不构成投资建议。
