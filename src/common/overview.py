# -*- coding: utf-8 -*-
"""四域联动分析总览页（PRD 08 §5 BI 对接）。

读取 outputs/*.csv 结论表，汇成单页 reports/index.html：
全局 KPI 信号灯 + 执行摘要 + 六模块报告导航 + 统一预警看板 + 结论数据集清单 + BI 四页建议。
不重算指标，纯聚合既有结论表；缺表自动跳过。

跑法：python -m src.common.overview（需先跑完 02–07 模块）。
"""
from __future__ import annotations
import pandas as pd

from . import sim_config as C
from .report import Report


def _load(name):
    p = C.OUTPUTS_DIR / f"{name}.csv"
    return pd.read_csv(p, encoding=C.ENCODING) if p.exists() else pd.DataFrame()


# 六模块报告导航（文件名 + 一句话定位）
MODULES = [
    ("sales_report.html", "02 销售域", "趋势季节性 · 客户分群画像 · 毛利 PVM 归因 · ABC · 交叉销售"),
    ("purchase_report.html", "03 采购域（中药材）", "价格异常 · 供应商分级 · 单点依赖 · 断供收入暴露"),
    ("finance_report.html", "04 财务域", "盈利能力 · CCC 三段分解 · 存货周转 · 现金流健康"),
    ("risk_report.html", "05 风险域", "坏账概率模型(可解释) · 评分卡 · 集中度 · 关联传导 · 行动清单"),
    ("cross_domain_report.html", "06 跨域联动（核心）", "贵细成本传导 · 备料覆盖 · 价值×风险矩阵 · 多跳暴露 · What-if"),
    ("forecast_alert_report.html", "07 预测与预警", "销售/需求/现金流/CLV 预测 · 8 类双层预警清单"),
]

# BI 四页建议（PRD 08 §5）
BI_PAGES = [
    ("四维联动总览", "营收/毛利/CCC/预警 KPI + 成本传导 + 价值风险矩阵（本页即其雏形）"),
    ("客户风险", "risk_customer_score / risk_action_list / cross_customer_value_risk，按风险等级下钻"),
    ("供应商与采购", "purchase_supplier_eval / purchase_material_summary / risk_supplier_score / cross_supply_exposure"),
    ("预测与预警", "forecast_sales / forecast_demand / forecast_cashflow + alert_list（预警看板主表）"),
]


def build_overview():
    rep = Report("TradeFin_Insight · 四域联动分析总览",
                 "达仁堂（中成药制造）· 销售 × 采购 × 财务 × 风险")

    fin = _load("finance_monthly_summary")
    risk = _load("risk_customer_score")
    alerts = _load("alert_list")
    cash = _load("forecast_cashflow")
    cvr = _load("cross_customer_value_risk")

    # ---- 全局 KPI ----
    cards, summary = [], []
    if not fin.empty:
        rev = pd.to_numeric(fin["营业收入"], errors="coerce").sum()
        gpr = (pd.to_numeric(fin["毛利率"], errors="coerce")).mean()
        ccc = pd.to_numeric(fin["CCC"], errors="coerce").iloc[-1]
        cards.append({"label": "累计营收(元)", "value": f"{rev:,.0f}"})
        cards.append({"label": "平均毛利率", "value": f"{gpr:.1%}",
                      "level": "green" if gpr > 0.30 else "yellow"})
        cards.append({"label": "期末CCC(天)", "value": f"{ccc:.0f}",
                      "level": "yellow" if ccc > 120 else "green"})
        summary.append(f"四域期间累计营收 {rev:,.0f} 元，平均毛利率 {gpr:.1%}，期末现金周期 CCC {ccc:.0f} 天。")
    if not risk.empty:
        n_high = (risk["风险等级"].astype(str) == "高风险D").sum()
        exposure = pd.to_numeric(risk["剩余应收"], errors="coerce").sum()
        cards.append({"label": "高风险客户数", "value": f"{n_high}",
                      "level": "red" if n_high > 0 else "green"})
        summary.append(f"高风险(D级)客户 {n_high} 家，应收敞口合计 {exposure:,.0f} 元，建议优先催收/收紧授信。")
    if not alerts.empty:
        n_red = (alerts["级别"].astype(str).str.contains("红")).sum()
        cards.append({"label": "🔴红色预警", "value": f"{n_red}",
                      "level": "red" if n_red > 0 else "green"})
        cards.append({"label": "预警总数", "value": f"{len(alerts)}"})
        byt = alerts["预警类型"].value_counts()
        summary.append(f"统一预警 {len(alerts)} 条（🔴{n_red}），覆盖 {alerts['预警类型'].nunique()} 类，"
                       f"最集中为「{byt.index[0]}」{byt.iloc[0]} 条。")
    if not cash.empty:
        n_gap = (cash["是否缺口"].astype(str) == "是").sum()
        cards.append({"label": "现金缺口月", "value": f"{n_gap}",
                      "level": "red" if n_gap > 2 else "green"})
    if not cvr.empty and "象限" in cvr:
        n_hvhr = (cvr["象限"].astype(str).str.contains("高价值高风险")).sum()
        summary.append(f"高价值高风险客户 {n_hvhr} 家——既是毛利主力又是坏账隐患，需保销售同时控敞口。")

    if cards:
        rep.kpi_cards(cards[:6])
    if summary:
        rep.exec_summary(summary[:5])

    # ---- 一、模块报告导航 ----
    rep.section("一、模块分析报告导航", "点击进入各域自包含 HTML 报告（与本页同目录）。")
    links = []
    for fname, title, desc in MODULES:
        exists = (C.REPORTS_DIR / fname).exists()
        mark = "" if exists else "（未生成）"
        href = f'<a href="{fname}" style="font-weight:600;color:#2c7be5;text-decoration:none">{title} →</a>'
        links.append(f'<div style="margin:8px 0;padding:8px 0;border-bottom:1px solid #eef2f6">'
                     f'{href}{mark}<div style="font-size:12.5px;color:#7f8c8d;margin-top:2px">{desc}</div></div>')
    rep.paragraph("".join(links))
    rep.close_section()

    # ---- 二、统一预警看板 ----
    if not alerts.empty:
        rep.section("二、统一预警看板（alert_list · BI 主表）", "规则×模型双层去重分级；🔴优先处置。")
        summ = (alerts.groupby(["预警类型", "级别"]).size().reset_index(name="条数")
                .sort_values("条数", ascending=False))
        rep.table(summ, max_rows=20)
        reds = alerts[alerts["级别"].astype(str).str.contains("红")].head(15)
        if not reds.empty:
            cols = [c for c in ["预警类型", "对象", "触发指标", "触发值", "阈值", "建议动作", "来源模块"]
                    if c in reds.columns]
            rep.paragraph("🔴 红色预警 Top（直接派发责任人）：")
            rep.table(reds[cols], max_rows=15)
        rep.close_section()

    # ---- 三、结论数据集 ----
    rep.section("三、结论数据集（outputs/ · BI 数据源）",
                "结论/指标级宽表，utf-8-sig，维度键统一可跨表关联下钻。")
    files = sorted(C.OUTPUTS_DIR.glob("*.csv"))
    rows = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding=C.ENCODING, nrows=0)
            ncol = len(df.columns)
            nrow = sum(1 for _ in open(f, encoding=C.ENCODING)) - 1
        except Exception:
            ncol = nrow = 0
        rows.append({"数据集": f.name, "行数": nrow, "列数": ncol})
    rep.table(pd.DataFrame(rows), max_rows=40, float_fmt="{:,.0f}")
    rep.close_section()

    # ---- 附录：BI 四页建议 ----
    rep.appendix(
        [("维度键", "客户编号 / 供应商编号 / 中药材编号 / 成品编号 / 月份 / 集团编号——全局一致，可跨表关联下钻")]
        + [(f"BI 页 {i+1}：{name}", desc) for i, (name, desc) in enumerate(BI_PAGES)]
        + [("规范", "本页与各报告遵守 PRD 08：统一模板（摘要/KPI信号灯/读图结论/洞察→建议/附录）+ 结论宽表（维度→指标→结论列序）")],
        title="附录：BI 四页对接建议 · 维度键 · 规范")

    return rep


def main():
    path = build_overview().save("index.html")
    print(f"完成。总览页：{path}")


if __name__ == "__main__":
    main()
