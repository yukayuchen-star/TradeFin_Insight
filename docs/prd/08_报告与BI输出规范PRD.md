# PRD 08 · 报告与 BI 输出规范

> TradeFin_Insight 横切规范 · 所有分析模块（02–07）共同遵守
> 版本 v0.1（待评审） · 上位：[00 总纲](00_产品需求总纲.md) · 数据：[01 数据字典](01_数据仿真与数据字典PRD.md)

---

## 1. 目标

统一两类核心交付的**格式、结构、命名、风格**，让 02–07 输出一致、可复用、可直接喂 BI。

- **HTML 报告**：给人看——图表 + **文字洞察结论与建议**。
- **结论 CSV**：给 BI 看——结论/指标级宽表数据源。

## 2. 目录与命名约定

```
reports/   <module>_report.html        # 如 sales_report.html / cross_domain_report.html
outputs/   <module>_<topic>.csv         # 如 sales_customer_profile.csv
data/graph/ graph_nodes.csv / graph_edges.csv   # 图谱（PRD 01 §2.2）
```
- 文件名英文小写下划线；CSV 列名**中文**（与数据字典一致）。
- 一律 `encoding='utf-8-sig'`。

## 3. HTML 报告规范

**3.1 结构（统一模板）**
1. 报告标题 + 生成时间 + 数据期间。
2. **执行摘要**：3~5 条最关键洞察（带数字）。
3. **KPI 指标卡**：本域核心指标 + 同比/环比 + 信号灯。
4. **图表区**：按 PRD 章节，每图配一句**读图结论**。
5. **洞察结论与建议**：每条"洞察 → 建议动作"，可落地。
6. 附录：口径说明、数据来源、模型与回测信息。

**3.2 技术要求**
- **自包含**：单文件可独立打开；CSS 内联，图表用 Plotly（内联）或 matplotlib 转 base64 内嵌。
- **图表库**：Plotly 优先（交互）；**无 Plotly 时 matplotlib 兜底**，不可因缺库报错。
- 中文字体兜底，避免方块；配色统一（红/黄/绿对应预警级别）。
- 提供统一生成器 `src/common/report.py`（KPI卡/章节/图表/洞察块/信号灯组件），各模块调用，**不各写一套**。

**3.3 反面清单**：禁止纯表格堆砌、禁止只有图没有结论、禁止把原始明细整张塞进报告。

## 4. 结论 CSV 规范

**4.1 性质**：是"结论/指标"级**宽表**，不是原始中间表；每行一个分析对象（客户/供应商/药材/成品/月份/预警），列为指标与结论。

**4.2 列设计**
- 维度列在前（编号 + 名称 + 关键属性），指标列在后，**结论/分级/建议列收尾**（如风险等级、象限标签、建议动作）。
- 指标含义以 [PRD 01 §9 口径库](01_数据仿真与数据字典PRD.md) 为准，跨表口径一致。
- 缺失值留空（不用 -999 等魔数）；比率用小数；金额单位元。

**4.3 主题结论表清单（汇总各模块）**
| 模块 | 结论 CSV |
|---|---|
| 02 销售 | customer_profile / product_summary / monthly_summary / cross_sell |
| 03 采购 | supplier_eval / material_summary / price_anomaly / monthly_summary |
| 04 财务 | monthly_summary / ccc_decomp / profit_diagnosis |
| 05 风险 | customer_score / action_list / supplier_score / concentration |
| 06 联动 | cost_transmission / material_coverage / customer_value_risk / supply_exposure / scenario_sim |
| 07 预测预警 | forecast_sales / forecast_demand / forecast_cashflow / **alert_list** |

> 每张表需在本 PRD 附录或各自模块 PRD 维护字段 schema；新增/改名需同步。

## 5. BI 对接建议

- `outputs/*.csv` 即 BI 数据源；`alert_list.csv` 作预警看板主表。
- 建议 BI 四页（呼应 project_plan）：四维联动总览 / 客户风险 / 供应商与采购 / 预测与预警。
- 维度键统一（客户编号/供应商编号/药材编号/成品编号/月份），便于跨表关联与下钻。
- **图谱可视化**（可选）：`graph_edges.csv` → networkx → Plotly/pyvis 导出交互网络图，嵌入 HTML。

## 6. 验收标准
- [ ] 02–07 报告均符合统一结构与自包含要求，缺图表库时 matplotlib 兜底可跑。
- [ ] 所有结论 CSV `utf-8-sig`、宽表、维度→指标→结论列序、口径与 PRD 01 §9 一致。
- [ ] 存在统一报告生成器并被各模块复用。
- [ ] 维度键全局一致，可跨表关联。
- [ ] 每份报告含执行摘要与"洞察→建议"，无纯表格堆砌。
