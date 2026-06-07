# TradeFin_Insight · 销售 × 采购 × 财务 × 风险 四域联动深度分析

面向**达仁堂**这类中成药制造企业（采购中药材 → 按 BOM 配方生产中成药 → 销售给医院/药店/医药商业公司）的一体化数据分析系统。打通销售、采购、财务、风险四大业务域的数据孤岛，以「**联动交叉**」为核心，通过特征工程 + 时间序列 + 可解释 ML，输出三类价值：

- **洞察** — 驱动因素识别、客户/供应商画像、毛利归因与贵细药材成本传导、周转与资金效率（CCC）、季节性分解。
- **预测** — 销售额、生产/药材采购需求、回款周期、现金流、客户生命周期价值（CLV）。
- **预警** — 逾期/坏账、供应商履约/断供、集中度超标、中药材价格异常、现金流危机/毛利压缩。

> 数据全部为**模拟数据**（固定随机种子可复现，详见 `docs/prd/01`），不含任何真实经营数据。

---

## 快速开始

项目使用 **uv 的 `.venv`** 运行（不是 conda）。一键跑通全链路：

```bash
# 端到端编排：01 数据仿真 → 02–07 六大分析 → BI 总览页（约 6 秒）
.venv/bin/python -m src.pipeline

# 常用参数
.venv/bin/python -m src.pipeline --no-sim          # 跳过数据仿真，复用现有 data/
.venv/bin/python -m src.pipeline --only 06,07,overview   # 只跑部分步骤
.venv/bin/python -m src.pipeline --keep-going      # 某步失败仍继续（默认遇错即停）

# 单独跑某个模块
.venv/bin/python -m src.analysis.risk_analysis     # 注意 07 模块名是 forecast_alert（无 _analysis 后缀）
```

产出：

- **HTML 报告** → `reports/`，总览入口 **`reports/index.html`**（六报告导航 + 全局 KPI 信号灯 + 统一预警看板）。每份报告自包含、可离线打开。
- **结论 CSV** → `outputs/`（`utf-8-sig` 宽表，维度→指标→结论列序，直接喂 BI）。

依赖安装：`pip install -r requirements.txt`（核心：pandas/numpy/scikit-learn/matplotlib/networkx；增强：lightgbm/prophet/statsmodels，缺失时各模块优雅降级走规则/统计兜底）。

---

## 模块地图

| 模块 | 入口 | 核心产出 |
|---|---|---|
| **数据仿真**（M1） | `src.common.simulate_data` | 25 张表（达仁堂中药制药数据模型）+ 图谱 `data/graph/` |
| **02 销售域** | `src.analysis.sales_analysis` | 趋势季节性 · 客户分群画像 · 毛利 PVM 归因 · ABC · 交叉销售 |
| **03 采购域** | `src.analysis.purchase_analysis` | 价格异常（3σ/STL/IForest 三法对照）· 供应商分级 · 单点依赖 · 断供收入暴露 · 需求 STL 异常 |
| **04 财务域** | `src.analysis.finance_analysis` | 盈利能力 · CCC 三段分解 · 三段存货周转 · 现金流健康 · STL 时序分解（趋势/季节/残差）|
| **05 风险域** | `src.analysis.risk_analysis` | 坏账概率模型（LightGBM 强正则浅树 + 原生 TreeSHAP）· 评分卡 · 集中度 · 关联传导 · 行动清单 |
| **06 跨域联动**（核心） | `src.analysis.cross_domain_analysis` | 贵细成本传导→毛利侵蚀 · 备料覆盖 · 客户价值×风险矩阵（+应收回收政策/风险调整后毛利/客户类型×品类毛利-回款矩阵）· 供应商应付政策（能晚付不早付，断供护栏）+账期×折扣权衡 · 营运资金释放总账 · 图谱多跳暴露 · What-if 情景 |
| **07 预测与预警** | `src.analysis.forecast_alert` | 销售/需求/现金流/CLV 预测（多方法回测择优）· 8 类规则×模型双层预警清单 |
| **08 报告/BI 规范** | `src.common.overview` | 统一模板（执行摘要+KPI信号灯+附录）+ `reports/index.html` 总览 + BI 四页建议 |

> 06/07 **消费** 02–05 的结论 CSV（不重复造单域指标）；采购↔生产↔销售经 **BOM 折算**联动（非同 SKU 直连）。

---

## 项目结构

```
TradeFin_Insight/
├── src/
│   ├── pipeline.py              # 端到端一键编排 01→07→overview
│   ├── common/                  # 数据层 + 横切基础设施
│   │   ├── simulate_data.py     #   25 表模拟数据生成入口
│   │   ├── sim_*.py             #   主数据/交易/图谱/配置 生成器
│   │   ├── data_loader.py       #   统一加载层（load_table/save_output，带缓存）
│   │   ├── feature_factory.py   #   特征工厂算子库（分组聚合/时序/图谱/WOE/STL…）
│   │   ├── report.py            #   统一 HTML 报告生成器（Report 组件）
│   │   └── overview.py          #   BI 总览页生成
│   └── analysis/                # 六大分析模块（02–07）
├── data/                        # 模拟数据（25 表，UTF-8 BOM）+ graph/ 图谱
├── outputs/                     # 结论 CSV（BI 数据源，utf-8-sig）
├── reports/                     # 自包含 HTML 报告 + index.html 总览
├── docs/prd/                    # 产品需求文档（00 总纲 + 01 数据字典 + 02–09 各域/横切规范）
├── Feature_Engineering/         # 借鉴案例（汲取范式，不照搬）
├── requirements.txt
└── CLAUDE.md                    # 长期工作约定（改代码前先读）
```

---

## 数据模型（`data/`，全部模拟）

按 `docs/prd/01` 生成 **25 张表**，覆盖：维度/主数据（客户 200、供应商 ~30、中药材 ~70、成品 ~30、BOM、日历）、采购域、生产域、销售域、库存域（原料/在制/成品三段）、财务域、风险/外部（授信变更/供应商风险/中药材价格指数）、评估（主体真值表，分析代码不读）。

- 关键联动键：`客户编号 / 供应商编号 / 中药材编号 / 成品编号 / 生产批次号 / 月份`。
- 数据**埋入可学习信号**（隐变量驱动 q_c/q_s、贵细药材价格冲击、季节性、集中度），并通过物料守恒 / 汇总=明细 / CCC 可复算等校验。

---

## 建模与方法亮点

- **可解释优先**：以可解释 ML + 统计时序为主，深度学习仅作可选增强；所有模型带**规则兜底**（依赖缺失/样本不足时优雅降级）。
- **坏账模型（05）**：LightGBM 强正则浅树（`max_depth=2`）为主模型，用其**原生 TreeSHAP**（`pred_contrib`，无需 shap 包）做逐客户解释。经主体真值表验证选型——默认深树过拟合含噪标签致真值 AUC 反降，强正则浅树在 holdout(≈0.82) 与真值 AUC(≈0.91) 上同时优于逻辑回归(0.73/0.87)。
- **销售预测（07）**：逐序列**多方法回测择优**——自实现趋势×季节 / statsmodels STL+ARIMA / Prophet 三法各做留出回测，自动选 MAPE 最低者，缺库/拟合失败逐法降级。
- **STL 时序分解**：财务营收/毛利率分离趋势/季节/残差；采购价格异常「3σ/STL/IForest 三法对照」取多法一致为高可信。
- **特征工厂**（`feature_factory.py`，呼应 `docs/prd/09`）：分组聚合、时序窗口、图谱（度/中心性/PageRank/社区/邻居聚合）、WOE/IV、STL 算子统一实现，各模块复用；含防特征爆炸护栏。
- **防泄漏**：监督特征标签窗口严格时间隔离；坏账主体真值表仅评估、分析代码不读。

---

## 可复现性

固定随机种子，全链路幂等可复跑。模拟数据连跑两次逐字节一致；坏账模型、预测（含 Prophet 不确定区间）等随机过程均已固定种子或快照还原 RNG，无全局副作用。

---

## 技术栈

Python 3.10+ · pandas / numpy · scikit-learn / LightGBM（原生 TreeSHAP）· statsmodels（STL）· Prophet（时序）· networkx（图谱）· matplotlib（报告内嵌图，base64 自包含）。当前栈：pandas 3.0 / numpy 2.4 / sklearn 1.8 / lightgbm 4.6 / prophet 1.3 / statsmodels 0.14。

---

## 文档

- **`CLAUDE.md`** — 项目长期工作约定（进度、运行环境、口径、原则），改代码前先读。
- **`docs/prd/`** — 完整产品需求：[00 总纲](docs/prd/00_产品需求总纲.md) · [01 数据仿真与数据字典](docs/prd/01_数据仿真与数据字典PRD.md) · [02–07 各域](docs/prd/) · [08 报告/BI 规范](docs/prd/08_报告与BI输出规范PRD.md) · [09 特征工程方法论](docs/prd/09_特征工程方法论PRD.md)。
- `project_plan.html` — 方向愿景（非已完成清单；口径以 `docs/prd/` 与实际代码为准）。
