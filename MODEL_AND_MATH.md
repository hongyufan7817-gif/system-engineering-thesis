# 模型构建思路与公式推导（供论文手撰写正文）

> 本文件把代码里的模型**完整翻译成数学表述**，并给出命题与证明思路。
> 所有公式均与 `code/src/optimize/model.py`、`twostage.py` 严格对应（见第 9 节对照表）。
> 写作时可直接据此写"第 4 章 模型构建"与"第 5 章 理论分析"。

---

## 0. 符号表

| 符号 | 含义 | 取值/来源 |
| --- | --- | --- |
| $N$ | 需求点集合，$|N|=50$ | 合成布局 |
| $J$ | 起降点集合，$|J|=8$ | 合成布局 |
| $T$ | 周期，$T=52$ 周 | — |
| $q$ | 单架载荷 (t)，$q=0.085$ | 大疆机型 |
| $m$ | 每起降点无人机数，$m=9$ | 假设 |
| $\text{days}$ | 每周作业天数，$6$ | 假设 |
| $\eta_t$ | 低温续航效率，$\eta_t\in(0,1]$ | 由气温标定（模块 B） |
| $D_{it}$ | 需求点 $i$ 第 $t$ 周需求 (t)，随机 | 合成（模块 E） |
| $\hat d_{it}$ | AI 预测需求 | — |
| $\sigma$ / $\sigma_t$ | AI 预测误差（标准差） | 静态/时变（模块 G） |
| $c_{\text{fleet}}$ | 单架购置价，$10^5$ 元 | 公开假设 |
| $\text{life}$ | 折旧年限，$8$ 年 | 假设 |
| $c^{\text{maint}}$ | 年维护，$2000$ 元 | 假设 |
| $r$ | 租赁年利率 | 台账中位数 $5.61\%$ |
| $c_{\text{op}}^{\text{buy}}$ | 直购单架次运营成本，$6$ 元 | 假设 |
| $c_{\text{op}}^{\text{lease}}$ | 租赁单架次运营成本，$8$ 元 | 假设 |
| $c_{\text{switch}}$ | 切换成本（退租/重谈），$5$ 万元/次 | 假设 |
| $p_s,p_o$ | 短缺/闲置惩罚 | 由错配刻画 |

---

## 1. 问题描述与两层不确定性（全文铰接点）

本文把不确定性**严格分离为两层**，各进一个约束，避免混用导致信息价值误估：

- **环境层（物理，非 AI 职责）**：早春低温压低电池续航 → 运力下界 $K_t^{\text{worst}}$。
- **信息层（AI 职责）**：AI 预测需求误差 $\sigma_t$ → 需求上界。

两层在每周产能约束处交汇：

$$\underbrace{\sum_i \hat d_{it} + \Gamma_t\,\hat w_t(\sigma_t)}_{\text{信息层：需求上界}}\ \le\ \underbrace{K_t^{\text{worst}}}_{\text{环境层：运力下界}},\quad \forall t.$$

评审问"不确定性在哪"，答"两边都是随机量：右边由气象经验分布标定，左边由 AI 误差刻画"。

---

## 2. 模块 B：环境层——低温续航随机化

### 2.1 电池衰减阶梯（实测标定）
$$\eta(T)=\begin{cases}1.00,&T\ge 25^\circ\text{C}\\0.95,&0^\circ\text{C}\\0.85,&-10^\circ\text{C}\\0.65,&-20^\circ\text{C}\\0,&-20^\circ\text{C 不可充电}\end{cases}$$

### 2.2 单周可用运力
$$K_t = m\cdot\text{days}\cdot q\cdot\eta_t .$$

### 2.3 真随机化（关键创新）
同一周 $t$ 在不同年份 $y$ 的 $\eta$ 不同，构成**经验分布**；鲁棒化取最坏：
$$K_t^{\text{worst}}=m\cdot\text{days}\cdot q\cdot\eta_t^{\min},\qquad \eta_t^{\min}=\min_{y}\eta(T_{ty}).$$
这样"低温续航不确定性"是**真随机**（而非文献阶梯常数），直接压低春耕周（$t\in[8,20]$）产能上界，构成"高峰撞低谷"的定量证据（命题 3 用）。

---

## 3. 模块 C/F：融资决策——"灵活性期权"结构（命题根源）

核心对立：**直购=刚性产能**，**租赁=柔性产能**。

| | 直购 (buy) | 租赁 (lease) |
| --- | --- | --- |
| 资本支出 | 一次性 $c_{\text{fleet}}\cdot K$ | 无 |
| 边际成本 | 低 $c_{\text{op}}^{\text{buy}}$ | 高 $c_{\text{op}}^{\text{lease}}$ |
| 产能刚性 | 刚性（错则闲置/短缺） | 柔性（可事后调） |

### 3.1 年化与周化成本（与代码一致）
直购年化：$c_{\text{buy}}=\dfrac{c_{\text{fleet}}}{\text{life}}+c^{\text{maint}}.$

租赁年化（资本回收系数）：$c_{\text{lease}}^{\text{ann}}=c_{\text{fleet}}\cdot\dfrac{r}{1-(1+r)^{-\text{life}}}.$

周化：$c_{\text{lease}}^{\text{wk}}=\dfrac{c_{\text{lease}}^{\text{ann}}}{52}.$

单位需求运营成本：$\;c^{\text{buy}}_{u}=\dfrac{c_{\text{op}}^{\text{buy}}}{q},\quad c^{\text{lease}}_{u}=\dfrac{c_{\text{op}}^{\text{lease}}}{q}.$

### 3.2 灵活性溢价（命题 1 的核心量）
$$\Pi(\sigma)=\mathbb{E}\big[C^{\text{buy}}(K^\star_{\text{buy}})\big]-\mathbb{E}\big[C^{\text{lease}}(K^\star_{\text{lease}})\big].$$

直觉：$\sigma$ 越大，直购越不敢多买（怕错配），租赁的"可避错"优势越大 → $\Pi(\sigma)$ 递增。当 $\Pi>0$ 时租赁更优。

---

## 4. 模块 C/F 融资模型——基准 MILP（确定性，`model.py`）

### 4.1 决策变量
- $N^{\text{buy}}\ge 0$：自有（直购）机队规模（默认整数）；
- $N^{\text{lease}}_{t}\ge 0$：第 $t$ 周租用机队；
- $S^{\text{buy}}_{t},S^{\text{lease}}_{t}\ge 0$：第 $t$ 周直购/租赁承担的运量 (t)。

### 4.2 目标函数（最小化年化总成本）
$$\min\;\; c_{\text{buy}}N^{\text{buy}}+\sum_{t\in T}\Big[c_{\text{lease}}^{\text{wk}}N^{\text{lease}}_{t}+c^{\text{buy}}_{u}S^{\text{buy}}_{t}+c^{\text{lease}}_{u}S^{\text{lease}}_{t}\Big].$$

（固定开点成本 $c_{\text{fix}}\cdot|J|$ 单独计入目标，代码中 `obj = res.fun + c_fix*n_depots`。）

### 4.3 约束（每周 $t$）
$$\begin{aligned}
&S^{\text{buy}}_{t}\le K_t\,N^{\text{buy}} &&\text{(直购产能上限)}\\
&S^{\text{buy}}_{t}\le D_{t} &&\text{(不超过需求)}\\
&S^{\text{buy}}_{t}+S^{\text{lease}}_{t}=D_{t} &&\text{(需求满足)}\\
&S^{\text{lease}}_{t}\le K_t\,N^{\text{lease}}_{t} &&\text{(租赁产能上限)}
\end{aligned}$$

其中 $K_t=m\cdot\text{days}\cdot q\cdot\eta_t$（与第 2 节一致）。

### 4.4 机理（写正文用）
直购须在**需求实现前**建刚性产能 $K_t N^{\text{buy}}$，$\sigma$ 大则不敢多买；租赁**可在需求实现后**按需调。这就是命题 1 的机理来源。

---

## 5. 两阶段随机规划（`twostage.py`，基准正确版）

### 5.1 阶段划分
- **一阶段**（需求实现前，仅知 $\sigma$）：决定 $N^{\text{buy}}$；
- **二阶段**（逐情景 $s$ 逐周 $t$）：按实际需求租 $N^{\text{lease}}_{t,s}$。

### 5.2 需求情景生成（模块 E 的抽样接口）
$$D_{t,s}=D^{\text{mean}}_{t}\big(1+\sigma\,\varepsilon_{t,s}\big),\quad \varepsilon_{t,s}\sim N(0,1),\ s=1,\dots,S.$$
（代码 `make_scenarios`，$S=30$，截断非负。$\lambda$=`demand_scale` 可整体缩放 $D^{\text{mean}}_t$。）

### 5.3 两阶段目标
$$\min\ c_{\text{buy}}N^{\text{buy}}+\frac1S\sum_{s}\sum_{t}\Big[c_{\text{lease}}^{\text{wk}}N^{\text{lease}}_{t,s}+c^{\text{buy}}_{u}S^{\text{buy}}_{t,s}+c^{\text{lease}}_{u}S^{\text{lease}}_{t,s}\Big].$$

### 5.4 约束（每情景 $s$、每周 $t$）
$$S^{\text{buy}}_{t,s}\le K_t N^{\text{buy}};\quad S^{\text{buy}}_{t,s}\le D_{t,s};\quad S^{\text{buy}}_{t,s}+S^{\text{lease}}_{t,s}=D_{t,s};\quad S^{\text{lease}}_{t,s}\le K_t N^{\text{lease}}_{t,s}.$$

> 备注：默认 `fleet_integer=False`（连续容量份额），整数版置 True。E2/E4/E5/E6 均在连续版下求解。

---

## 6. 模块 D：$\sigma$ → 不确定集标定

盒式宽度：$\hat w_t(\sigma_t)=k\,\sigma_t,\ k\in\{1,2,3\}.$

| 组 | 宽度 | 含义 | 对应代码 |
| --- | --- | --- | --- |
| 无 AI | 历史逐周 $[\min,\max]$ | 最宽 | `no_ai_box.csv` |
| AI-Chronos | $k\sigma_{\text{Chronos}}$ | 较宽 | E1 $\sigma=0.30$ |
| AI-LSTM | $k\sigma_{\text{LSTM}}$ | 较窄 | E1 $\sigma=0.15$ |

主范式用**预算不确定集 RO**（$\Gamma_t$ 控保守度）；DRO 作稳健性附录。

---

## 7. 模块 G：动态学习 $\sigma_t$ 与切换时机 $t^\*$

### 7.1 指数学习路径
$$\sigma_t=\sigma_\infty+(\sigma_0-\sigma_\infty)\,e^{-(t-1)/\tau},\qquad \sigma_0>\sigma_\infty\ge 0.$$
（代码 `sigma_at(t, tau)`：$\sigma_0=0.30,\ \sigma_\infty=0.05,\ \tau=8$。）

### 7.2 贝叶斯后验方差（$\sigma_t$ 决定"信息精度"）
高斯共轭下，观测方差 $\sigma_t^2$，后验方差确定性下降：
$$v_t=\Big(\frac1{v_0}+\sum_{k=1}^{t}\frac1{\sigma_k^2}\Big)^{-1}.$$
（代码 `posterior_var`，$v_0=1$。$v_t$ 越小＝信息越充分。）

### 7.3 两层切换决策（`dynamic_switch.py` 的正确口径）
把"何时买"写成最优停时。买入周 $t^\*$ 的期望总成本：
$$C^{\text{buy}}(t^\*)=\underbrace{c_{\text{lease}}^{\text{wk}}(t^\*-1)}_{\text{买前租赁}}+\underbrace{c_{\text{switch}}}_{\text{一次性}}+\underbrace{c^{\text{buy}}_{u}(T-t^\*+1)}_{\text{买后运营}}+\underbrace{\kappa\,(T-t^\*+1)\,v_{t^\*}}_{\text{错配风险}}$$
保持全年租赁：$C^{\text{never}}=c_{\text{lease}}^{\text{wk}}T$。

**关键分解（务必写清，避免审稿误解）**：
1. **买不买**：比较 $\min_{t^\*}C^{\text{buy}}$ 与 $C^{\text{never}}$；由 $c_{\text{switch}}$ 决定阈值。
   - $c_{\text{switch}}$ 是**一次性沉没**，对任意 $t^\*$ 相同 → **不影响 $t^\*$**，只决定买/不买。
2. **何时买**：若决定买，$t^\*=\arg\min_{t}C^{\text{buy}}(t)$，由错配风险 $\kappa$、学习速度 $\tau$、先验 $v_0$ 驱动。

### 7.4 阈值形式（与蓝图一致）
$$t^\*=\min\{t:\ \sigma_t\le\sigma^\*\}.$$
若 $\sigma_\infty>\sigma^\*$（信息永远不够好）则 $t^\*=+\infty$（全程租赁）——**本身即管理结论**。

---

## 8. 核心命题与证明思路

### 命题 1（灵活性溢价单调 + 阈值 $\sigma^\*$）
**命题**：设需求 $D\sim(\mu,\sigma^2)$，直购刚性、租赁柔性，边际成本线性、错配惩罚凸（短缺 $p_s$、闲置 $p_o$）。则 $\Pi(\sigma)$ 关于 $\sigma$ 严格递增，存在唯一阈值 $\sigma^\*$ 使
$$\sigma\lessgtr\sigma^\*\iff \Pi(\sigma)\lessgtr 0\iff \textbf{直购/租赁}.$$
**证明思路（三选一，建议②为主）**：
① 解析：正态+分段线性下最优产能 $K^\star$ 为分位数解 $\Phi^{-1}(\cdot)$，$\partial\mathbb E[C]/\partial\sigma$ 由凸惩罚卷积核给正号；
② 半解析：$\Pi$ 写成离散"期权价值"，引用 vega>0（Black-Scholes 类比）→ 单调；
③ 数值兜底：$\sigma$ 网格扫描 + 置信带（本文 E2 即此）。

### 命题 2（信息价值 VoI）
**命题**：有 AI（较窄集合）的鲁棒最优期望成本 $\le$ 无 AI（最宽集合），差值 $\text{VoI}(\sigma)$ 随 $\sigma$ 递减。
**证明思路**：不确定集嵌套 $A_{\text{AI}}\subseteq A_{\text{noAI}}\Rightarrow$ 可行域单调 $\Rightarrow$ 最优值单调；VoI 为两最优值之差。（E1 数值印证：$\text{VoI}\approx1100$ 元。）

### 命题 3（低温 → 租赁偏好）
**命题**：当 $K_t^{\text{worst}}$ 因低温下降（春耕周 $\eta_t^{\min}\le0.95$），租赁相对吸引力上升。
**证明思路**：产能下界 $K_t$ 下降 ⇒ 刚性直购的相对错配概率上升 ⇒ $\Pi$ 上升 ⇒ 更偏租赁。（E4 数值印证。）

### 命题 4（动态学习下的最优切换时机 $t^\*$）
**命题**：在指数学习路径与切换成本下，$t^\*=\min\{t:\sigma_t\le\sigma^\*\}$，且比较静态：$\tau\downarrow\Rightarrow t^\*\downarrow$；$\sigma_0\uparrow\Rightarrow t^\*\uparrow$；$c_{\text{switch}}\uparrow\Rightarrow t^\*\uparrow$；若 $\sigma_\infty>\sigma^\*$ 则 $t^\*=+\infty$。
**证明思路**：写成最优停时；因 $\sigma_t$ 单调递减、$\Pi(\sigma)$ 单调递增，停时阈值结构成立（one-sided threshold / 单交叉），对 $(\tau,\sigma_0,c_{\text{switch}})$ 求导得符号。

> **重要口径修正（相对蓝图）**：数值模块（`dynamic_switch.py`）已把 $c_{\text{switch}}$ 的影响**正确分离**——
> $c_{\text{switch}}$ 是沉没成本，决定"买不买"而非"何时买"；"何时买"由 $\kappa,\tau,v_0$ 决定。
> 蓝图命题 4 说"$c_{\text{switch}}\uparrow\Rightarrow t^\*\uparrow$"应理解为：$c_{\text{switch}}$ 过大时**永不切换**（$t^\*=\infty$），而非推迟到某个有限周。

---

## 9. 代码 ↔ 公式 对照表（论文手核对用）

| 公式 | 代码位置 | 说明 |
| --- | --- | --- |
| 年化/周化成本 $\S3.1$ | `model.py: buy_annual/lease_week`, `twostage.py: 同` | `lease_annual_factor` 为资本回收系数 |
| 产能 $K_t$ $\S2.2$ | `cap[t]=m*days*q*eta_week[t]` | eta 来自 `eta_bounds_by_week.csv` |
| 基准 MILP 目标/约束 $\S4$ | `model.py: solve()` | 单情景 |
| 两阶段目标/约束 $\S5$ | `twostage.py: solve()` | $S$ 情景均值 |
| 情景抽样 $\S5.2$ | `twostage.py: make_scenarios()` | $D(1+\sigma\varepsilon)$ |
| 学习路径 $\S7.1$ | `dynamic_switch.py: sigma_at()` | $\sigma_\infty+(\sigma_0-\sigma_\infty)e^{-(t-1)/\tau}$ |
| 后验方差 $\S7.2$ | `dynamic_switch.py: posterior_var()` | 高斯共轭 |
| 停时成本 $\S7.3$ | `dynamic_switch.py: buy_costs()/decide()` | 两层分解 |
| $\Pi(\sigma)$ 数值 $\S3.2$ | `experiments/run_experiments.py: E2` | 买/租占比随 $\sigma$ |

---

## 10. 参数表（默认值，论文表 2 用）

| 参数 | 符号 | 默认 | 性质 |
| --- | --- | --- | --- |
| 载荷 | $q$ | 0.085 t | 官网真实 |
| 每点机数×天数 | $m\cdot\text{days}$ | $9\times6$ | 假设 |
| 购置价 | $c_{\text{fleet}}$ | $10^5$ 元 | 公开假设 |
| 折旧 | life | 8 年 | 假设 |
| 年维护 | $c^{\text{maint}}$ | 2000 元 | 假设 |
| 租赁利率 | $r$ | 5.61%（样本中位） | 台账真实 |
| 直购运营 | $c^{\text{buy}}_{\text{op}}$ | 6 元/架次 | 假设 |
| 租赁运营 | $c^{\text{lease}}_{\text{op}}$ | 8 元/架次 | 假设 |
| 学习初值/平台/时间常数 | $\sigma_0,\sigma_\infty,\tau$ | 0.30 / 0.05 / 8 | 假设（可敏） |
| 切换成本 | $c_{\text{switch}}$ | 5 万元 | 假设（可敏） |
| 情景数 | $S$ | 30 | 设计 |
