# -*- coding: utf-8 -*-
"""财务域分析模块（PRD 04）。

产出：reports/finance_report.html + outputs/finance_{monthly_summary,ccc_decomp,profit_diagnosis}.csv
分析：盈利趋势 / CCC 瀑布分解(DSO×三段DIO×DPO) / 三段存货周转 / 现金流健康 / 毛利量价成本诊断。
纯统计 + 可解释加法分解，无黑盒模型。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..common import sim_config as C
from ..common.data_loader import load_table, save_output
from ..common.report import Report
from ..common import feature_factory as ff
from .sales_analysis import _profit_pvm   # 复用逐成品 PVM 归因


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ============ 月度财务指标 ============
def build_monthly(fin, cf):
    m = fin.merge(cf[["月份", "经营活动现金流", "现金净增加额"]], on="月份", how="left")
    for c in ["营业收入", "营业成本", "毛利率", "净利率", "期间费用率", "DSO", "DPO", "DIO", "CCC",
              "期末原料存货", "期末在制存货", "期末成品存货", "应收应付净头寸",
              "期末现金余额", "净利润", "经营活动现金流", "期间费用"]:
        m[c] = _num(m[c])
    # 三段 DIO（分母统一营业成本，和=总DIO）
    m["原料DIO"] = m["期末原料存货"] / m["营业成本"] * C.CALC_DAYS_MONTH
    m["在制DIO"] = m["期末在制存货"] / m["营业成本"] * C.CALC_DAYS_MONTH
    m["成品DIO"] = m["期末成品存货"] / m["营业成本"] * C.CALC_DAYS_MONTH
    # 现金含量 & 安全垫 & 缺口
    m["现金含量"] = (m["经营活动现金流"] / m["净利润"].replace(0, np.nan)).clip(-5, 5)
    m["月刚性支出"] = m["营业成本"] + m["期间费用"]
    m["现金安全垫月数"] = m["期末现金余额"] / m["月刚性支出"]
    m["现金缺口"] = (m["经营活动现金流"] < 0).map({True: "是", False: "否"})
    # 趋势
    m["毛利率_环比"] = m["毛利率"].diff()
    m["CCC_环比"] = m["CCC"].diff()
    return m


# ============ CCC 瀑布分解 ============
def build_ccc_decomp(m):
    d = m[["月份", "DSO", "DPO", "DIO", "CCC", "原料DIO", "在制DIO", "成品DIO"]].copy()
    d["ΔCCC"] = d["CCC"].diff()
    d["ΔDSO"] = d["DSO"].diff()
    d["ΔDPO"] = d["DPO"].diff()
    d["Δ原料DIO"] = d["原料DIO"].diff()
    d["Δ在制DIO"] = d["在制DIO"].diff()
    d["Δ成品DIO"] = d["成品DIO"].diff()
    # 主因：对 ΔCCC 贡献绝对值最大的分项（DPO 取负贡献）
    comp = pd.DataFrame({
        "应收(DSO)↑": d["ΔDSO"], "原料囤积↑": d["Δ原料DIO"], "在制↑": d["Δ在制DIO"],
        "成品滞销↑": d["Δ成品DIO"], "付款提前(DPO↓)": -d["ΔDPO"],
    })
    d["CCC恶化主因"] = comp.fillna(-np.inf).idxmax(axis=1).where(d["ΔCCC"] > 0, "—")
    return d


# ============ 毛利诊断（量价成本，逐成品 PVM 聚合）============
def build_profit_diagnosis(sale, m):
    pvm = _profit_pvm(sale).rename(columns={
        "销量效应": "收入(销量)效应", "价格效应": "价格效应", "成本效应": "单位成本效应"})
    out = m[["月份", "毛利率", "毛利率_环比"]].merge(pvm, on="月份", how="left")
    eff = out[["收入(销量)效应", "价格效应", "单位成本效应"]]
    out["毛利变动主因"] = eff.abs().fillna(-np.inf).idxmax(axis=1).where(eff.notna().any(axis=1), "—")
    return out


# ============ 洞察 ============
def make_insights(m, ccc, prof):
    ins = []
    # CCC 趋势
    rises = (m["CCC_环比"] > 0)
    max_run = (rises.groupby((~rises).cumsum()).cumcount() + 1).where(rises, 0).max()
    ccc_chg = m["CCC"].iloc[-1] - m["CCC"].iloc[0]
    main = ccc[ccc["ΔCCC"] > 0]["CCC恶化主因"].mode()
    main_txt = main.iloc[0] if len(main) else "—"
    ins.append((f"CCC 从 {m['CCC'].iloc[0]:.0f} 天变化至 {m['CCC'].iloc[-1]:.0f} 天（累计{'+' if ccc_chg>=0 else ''}{ccc_chg:.0f}），"
                f"最长连续上升 {int(max_run)} 个月，恶化主因多为「{main_txt}」。",
                "针对主因施策：压缩对应环节占用（联动 03 采购/02 销售/06）。",
                "yellow" if max_run >= 3 else "info"))
    # 毛利诊断：成本效应最差月
    if prof["单位成本效应"].notna().any():
        w = prof.loc[prof["单位成本效应"].idxmin()]
        ins.append((f"{w['月份']} 单位成本效应拖累毛利 {w['单位成本效应']:,.0f} 元（贵细药材涨价传导）。",
                    "调价/锁价/配方优化，监控贵细药材成本占比（联动 06）。", "yellow"))
    # 现金流健康
    gap = m[m["现金缺口"] == "是"]
    cushion = m["现金安全垫月数"].iloc[-1]
    ins.append((f"经营现金流为负的月份 {len(gap)} 个；期末现金安全垫 {cushion:.1f} 个月。",
                "缺口月加速回款/延缓非关键付款；安全垫偏低时安排融资。",
                "red" if (len(gap) > 6 or cushion < 1.5) else "green"))
    # 利润-现金背离
    div = m[(m["净利润"] > 0) & (m["经营活动现金流"] < 0)]
    if len(div):
        ins.append((f"{len(div)} 个月「账面盈利但经营现金流为负」（利润≠现金）。",
                    "排查应收与存货占用，关注回款质量。", "yellow"))
    # 盈利能力
    ins.append((f"整体毛利率 {m['毛利率'].mean():.1%}、净利率 {m['净利率'].mean():.1%}。",
                "维持中成药高毛利优势，控费提净利。", "info"))
    return ins


# ============ 报告 ============
def build_report(m, ccc, prof, stl=None, stl_meta=None):
    rep = Report("财务域分析报告", f"达仁堂 · 数据期间 {m['月份'].min()} ~ {m['月份'].max()}")
    ins = make_insights(m, ccc, prof)
    cushion = m["现金安全垫月数"].iloc[-1]
    rep.kpi_cards([
        {"label": "累计营收(元)", "value": f"{m['营业收入'].sum():,.0f}"},
        {"label": "平均毛利率", "value": f"{m['毛利率'].mean():.1%}"},
        {"label": "平均净利率", "value": f"{m['净利率'].mean():.1%}"},
        {"label": "期末CCC(天)", "value": f"{m['CCC'].iloc[-1]:.0f}"},
        {"label": "现金安全垫(月)", "value": f"{cushion:.1f}",
         "level": "red" if cushion < 1.5 else ("yellow" if cushion < 3 else "green")},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])
    x = m["月份"]; step = max(1, len(x) // 12)
    # 1 盈利能力
    rep.section("一、盈利能力趋势")
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(x, m["毛利率"], marker="o", ms=3, label="毛利率", color="#2c7be5")
    ax.plot(x, m["净利率"], marker="s", ms=3, label="净利率", color="#27ae60")
    ax.set_xticks(x[::step]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=8); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    rep.chart(fig, "毛利率/净利率走势——可观察贵细药材价格冲击对毛利率的压缩。")
    rep.close_section()

    # 1b STL 时序分解（趋势/季节/残差）
    if stl is not None and not stl.empty:
        stl_meta = stl_meta or {}
        rep.section("一·补、STL 时序分解（趋势 / 季节 / 残差）",
                    "用 STL 把营收与毛利率分离为长期趋势、年度季节、不规则残差——回答“下滑里多少是趋势、多少是季节、多少是一次性冲击”。")
        for label in ["营收", "毛利率"]:
            d = stl[stl["指标"] == label].sort_values("月份")
            if d.empty:
                continue
            mt = stl_meta.get(label, {})
            fig, axes = plt.subplots(4, 1, figsize=(9, 6.2), sharex=True)
            for ax, col, c in zip(axes, ["原值", "趋势", "季节", "残差"],
                                  ["#2c3e50", "#2c7be5", "#27ae60", "#e74c3c"]):
                ax.plot(d["月份"], d[col], color=c, lw=1.4, marker="o", ms=2)
                ax.set_ylabel(col, fontsize=8); ax.tick_params(labelsize=6)
                if col == "残差":
                    ax.axhline(0, color="#888", lw=.5)
                    ab = d[d["是否残差异常"] == "是"]
                    if not ab.empty:
                        ax.scatter(ab["月份"], ab["残差"], color="#c0392b", s=28, zorder=5)
            xs = list(d["月份"]); step = max(1, len(xs) // 12)
            axes[-1].set_xticks(range(0, len(xs), step))
            axes[-1].set_xticklabels(xs[::step], rotation=45, fontsize=6)
            cap = (f"{label} STL 分解：季节强度 {mt.get('季节强度','—')}（季节项振幅/总振幅）、"
                   f"残差强度 {mt.get('残差强度','—')}、趋势净变化 {mt.get('趋势净变化','—')}"
                   f"{'（比率）' if label=='毛利率' else '（元）'}；红点=残差异常月（|z|>2，一次性冲击候选）。")
            rep.chart(fig, cap)
        gm = stl_meta.get("毛利率", {})
        if gm:
            tn = gm.get("趋势净变化", 0)
            direction = "下行" if tn < 0 else "上行"
            n_ab = int((stl[(stl["指标"] == "毛利率") & (stl["是否残差异常"] == "是")]).shape[0])
            rep.insights([(
                f"毛利率呈长期{direction}趋势（趋势净变化 {tn:+.4f}），季节强度 {gm.get('季节强度','—')}，"
                f"识别残差异常月 {n_ab} 个（一次性冲击候选）。",
                "区分应对：趋势性下滑→成本结构/调价（联动 06 成本传导）；季节性→旺季备货节奏；残差冲击→定位单月事件复盘。",
                "yellow" if tn < 0 else "green")])
        rep.close_section()

    # 2 营运资金 CCC
    rep.section("二、营运资金效率 CCC = DSO + DIO − DPO")
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(x, m["DSO"], label="DSO(应收)", color="#e74c3c")
    ax.plot(x, m["DIO"], label="DIO(存货)", color="#f39c12")
    ax.plot(x, m["DPO"], label="DPO(应付)", color="#27ae60")
    ax.plot(x, m["CCC"], label="CCC", color="#2c3e50", lw=2)
    ax.set_xticks(x[::step]); ax.tick_params(axis="x", rotation=45, labelsize=7); ax.legend(fontsize=8)
    rep.chart(fig, "现金周期及其构成（天）。")
    # CCC 瀑布：首→末 分解
    _waterfall(rep, ccc, m)
    rep.close_section()
    # 3 三段存货周转
    rep.section("三、三段存货周转（原料/在制/成品 DIO）")
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.stackplot(x, m["原料DIO"], m["在制DIO"], m["成品DIO"],
                 labels=["原料", "在制", "成品"], colors=["#2c7be5", "#f39c12", "#27ae60"], alpha=.8)
    ax.set_xticks(x[::step]); ax.tick_params(axis="x", rotation=45, labelsize=7); ax.legend(fontsize=8)
    rep.chart(fig, "存货周转天数三段分解——定位资金被压在哪一段。")
    rep.close_section()
    # 4 现金流健康
    rep.section("四、现金流健康")
    fig, ax = plt.subplots(figsize=(9, 3))
    colors = ["#e74c3c" if v < 0 else "#27ae60" for v in m["经营活动现金流"]]
    ax.bar(x, m["经营活动现金流"], color=colors, label="经营现金流")
    ax2 = ax.twinx(); ax2.plot(x, m["期末现金余额"], color="#2c3e50", lw=1.5, label="期末现金")
    ax.set_xticks(x[::step]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.axhline(0, color="#888", lw=.6); ax.legend(fontsize=8, loc="upper left")
    rep.chart(fig, "经营活动现金流(红=为负) 与 期末现金余额。")
    rep.close_section()
    # 5 洞察
    rep.section("五、洞察结论与决策建议")
    rep.insights(ins)
    rep.close_section()
    rep.appendix([
        ("数据来源", "财务月度汇总表/现金流量月度表/销售订单明细表"),
        ("口径", "CCC=DSO+DIO−DPO（DIO 三段=原料/在制/成品）；毛利率=毛利/营收；现金安全垫=期末现金/月均现金支出；口径见 PRD 01 §9"),
        ("方法", "CCC 首末月加法瀑布分解；毛利单位量价成本效应分解；自检：瀑布各项之和≈ΔCCC（误差<5%）"),
    ])
    return rep


def _waterfall(rep, ccc, m):
    """CCC 首月→末月 的加法分解瀑布。"""
    comps = {
        "起期CCC": m["CCC"].iloc[0],
        "ΔDSO": ccc["ΔDSO"].sum(),
        "Δ原料DIO": ccc["Δ原料DIO"].sum(),
        "Δ在制DIO": ccc["Δ在制DIO"].sum(),
        "Δ成品DIO": ccc["Δ成品DIO"].sum(),
        "−ΔDPO": -ccc["ΔDPO"].sum(),
        "末期CCC": m["CCC"].iloc[-1],
    }
    labels = list(comps.keys()); vals = list(comps.values())
    fig, ax = plt.subplots(figsize=(8, 3))
    cum = vals[0]; ax.bar(0, vals[0], color="#2c3e50")
    for i in range(1, len(vals) - 1):
        c = "#e74c3c" if vals[i] >= 0 else "#27ae60"
        ax.bar(i, vals[i], bottom=cum if vals[i] >= 0 else cum + vals[i], color=c)
        cum += vals[i]
    ax.bar(len(vals) - 1, vals[-1], color="#2c3e50")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, fontsize=7, ha="right")
    ax.set_ylabel("天")
    rep.chart(fig, "CCC 变动瀑布分解（红=拉长周期，绿=缩短）——定位营运资金恶化/改善来源。")


# ============ STL 时序分解（算子D：趋势/季节/残差）============
def build_stl(m, period=12):
    """对营收与毛利率做 STL 分解，分离 趋势/季节/残差。
    statsmodels 缺失或样本 <2 周期 → 返回 (空表, {})，报告与 CSV 优雅跳过。"""
    md = m.sort_values("月份")
    out, meta = [], {}
    for col, label in [("营业收入", "营收"), ("毛利率", "毛利率")]:
        comp, mt = ff.stl_decompose(md[col].values, list(md["月份"]), period=period)
        if comp is None:
            continue
        comp.insert(0, "指标", label)
        # 残差异常月：|残差| > 2σ
        sd = comp["残差"].std() or 1.0
        comp["残差z"] = (comp["残差"] / sd).round(3)
        comp["是否残差异常"] = (comp["残差z"].abs() > 2).map({True: "是", False: "否"})
        out.append(comp)
        meta[label] = mt
    stl = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return stl, meta


def main():
    fin = load_table("财务月度汇总表")
    cf = load_table("现金流量月度表")
    sale = load_table("销售订单明细表")

    print("[1/3] 月度财务指标 + CCC/毛利分解 + STL 时序分解 ...")
    m = build_monthly(fin, cf)
    ccc = build_ccc_decomp(m)
    prof = build_profit_diagnosis(sale, m)
    stl, stl_meta = build_stl(m)

    print("[2/3] 写结论 CSV ...")
    ms_cols = ["月份", "营业收入", "营业成本", "毛利率", "净利率", "期间费用率",
               "DSO", "DPO", "DIO", "原料DIO", "在制DIO", "成品DIO", "CCC",
               "应收应付净头寸", "经营活动现金流", "期末现金余额", "现金含量",
               "现金安全垫月数", "现金缺口"]
    save_output(m[ms_cols].round(4), "finance_monthly_summary.csv")
    save_output(ccc.round(4), "finance_ccc_decomp.csv")
    save_output(prof.round(4), "finance_profit_diagnosis.csv")
    if not stl.empty:
        save_output(stl.round(6), "finance_stl_decomp.csv")

    print("[3/3] 生成 HTML 报告 ...")
    path = build_report(m, ccc, prof, stl, stl_meta).save("finance_report.html")
    # 自检
    rec = (ccc["ΔDSO"] + ccc["Δ原料DIO"] + ccc["Δ在制DIO"] + ccc["Δ成品DIO"] - ccc["ΔDPO"])
    err = (rec - ccc["ΔCCC"]).abs().sum() / max(ccc["ΔCCC"].abs().sum(), 1)
    seg = (m["原料DIO"] + m["在制DIO"] + m["成品DIO"] - m["DIO"]).abs().max()
    print(f"  ΔCCC 分解误差(占比)={err:.4%}  {'✅' if err < 0.01 else '⚠️'}")
    print(f"  三段DIO之和 vs 总DIO 最大误差={seg:.4f}  {'✅' if seg < 0.5 else '⚠️'}")
    if not stl.empty:
        print(f"  STL 分解：{stl_meta}")
    else:
        print("  STL 分解：跳过（statsmodels 缺失或样本不足，降级）")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
