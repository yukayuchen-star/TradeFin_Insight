# -*- coding: utf-8 -*-
"""跨域联动交叉分析模块（PRD 06 · ★核心创新点）。

把销售/采购/财务/风险四域串成一条经营链路，做单域看不到的交叉洞察：
  1 贵细药材成本传导→毛利侵蚀  2 采购-生产-销售备料覆盖  3 CCC 三域协同
  4 客户价值×信用风险矩阵      5 供应链风险传导→收入暴露(图谱多跳)
  6 应收应付净头寸→现金流       + What-if 情景模拟(牛黄涨价/独家断供/Top1流失)

消费 02–05 的结论 CSV 并做交叉，不重复造单域结论。图谱传导基于 graph_edges 基础边多跳拼接。
产出：reports/cross_domain_report.html + outputs/cross_{cost_transmission,material_coverage,
      customer_value_risk,supply_exposure,scenario_sim}.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

from ..common import sim_config as C
from ..common.data_loader import load_table, load_graph_edges, save_output
from ..common.report import Report

# 备料覆盖率为「月供给」（库存/月消耗）；仿真稳态精益备货约 0.4 月，故按各类别自身基准的
# 相对偏离判异常：显著低于常态=缺料风险、显著高于=积压。
SHORTAGE_REL, OVERSTOCK_REL = 0.70, 2.0


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_output(name):
    """读取 02–05 已产出的结论 CSV（跨域消费）。"""
    p = C.OUTPUTS_DIR / f"{name}.csv"
    return pd.read_csv(p, encoding=C.ENCODING) if p.exists() else pd.DataFrame()


# ============ 主题1：贵细药材成本传导 → 毛利侵蚀 ============
def build_cost_transmission(feed, prod_order, price_index, sale):
    # 投料 → 生产批次月份/产量
    po = prod_order[["生产批次号", "成品编号", "成品名称", "实际产量", "月份"]].copy()
    f = feed.merge(po[["生产批次号", "月份"]], on="生产批次号", how="left")
    f["贵细成本"] = f["投料成本"] * (f["是否贵细稀缺"] == "是")
    f["牛黄成本"] = f["投料成本"] * (f["中药材名称"] == C.GUIXI_SHOCK_MATERIAL)
    g = f.groupby(["成品编号", "月份"]).agg(总投料成本=("投料成本", "sum"),
                                          贵细投料成本=("贵细成本", "sum"),
                                          牛黄投料成本=("牛黄成本", "sum")).reset_index()
    # 产量（按成品×月份对生产订单去重求和）
    qty = po.groupby(["成品编号", "月份"]).agg(产量=("实际产量", "sum"),
                                            成品名称=("成品名称", "first")).reset_index()
    ct = g.merge(qty, on=["成品编号", "月份"], how="left")
    ct["单位药材成本"] = ct["总投料成本"] / ct["产量"].replace(0, np.nan)
    ct["贵细成本占比"] = (ct["贵细投料成本"] / ct["总投料成本"]).fillna(0)
    ct["含牛黄"] = ct["牛黄投料成本"] > 0
    # 价格指数（牛黄单列 + 贵细类）
    nh = price_index[price_index["药材类别"] == C.GUIXI_SHOCK_MATERIAL][["月份", "价格指数"]] \
        .rename(columns={"价格指数": "牛黄价格指数"})
    gx = price_index[price_index["药材类别"] == "贵细药材"][["月份", "价格指数"]] \
        .rename(columns={"价格指数": "贵细价格指数"})
    ct = ct.merge(nh, on="月份", how="left").merge(gx, on="月份", how="left")
    ct["价格指数"] = np.where(ct["含牛黄"], ct["牛黄价格指数"], ct["贵细价格指数"])
    # 销售毛利率（成品×月份）
    sm = sale.groupby(["成品编号", "月份"]).agg(销售额=("销售金额", "sum"),
                                             毛利=("毛利", "sum"), 销量=("数量", "sum")).reset_index()
    sm["毛利率"] = sm["毛利"] / sm["销售额"]
    ct = ct.merge(sm[["成品编号", "月份", "销售额", "销量", "毛利率"]], on=["成品编号", "月份"], how="left")
    # 毛利侵蚀额 = (单位药材成本 − 冲击前基线) × 当月销量；传导弹性 = %Δ成本 / %Δ价格
    ct = ct.sort_values(["成品编号", "月份"])
    rows = []
    for pid, d in ct.groupby("成品编号"):
        d = d.copy()
        pre = d[d["月份"] < C.GUIXI_SHOCK_MONTH]["单位药材成本"].median()
        base = pre if pd.notna(pre) else d["单位药材成本"].median()
        d["毛利侵蚀额"] = -((d["单位药材成本"] - base) * d["销量"].fillna(0)).clip(lower=None)
        d["毛利侵蚀额"] = d["毛利侵蚀额"].where(d["单位药材成本"] > base, 0.0)
        # 弹性：log 变化回归
        dd = d.dropna(subset=["单位药材成本", "价格指数"])
        elas = np.nan
        if len(dd) >= 4 and dd["价格指数"].nunique() > 2:
            lp = np.log(dd["价格指数"].clip(lower=1e-6)); lc = np.log(dd["单位药材成本"].clip(lower=1e-6))
            if lp.std() > 1e-6:
                elas = float(np.polyfit(lp, lc, 1)[0])
        d["传导弹性"] = elas
        rows.append(d)
    ct = pd.concat(rows, ignore_index=True)
    return ct


# ============ 主题2：采购-生产-销售备料覆盖 ============
def build_material_coverage(feed, inv, matmaster):
    cat = matmaster.set_index("中药材编号")["药材类别"]
    f = feed.copy()
    f["月份"] = pd.to_datetime(f["投料日期"], errors="coerce").dt.strftime("%Y-%m")
    f["药材类别"] = f["中药材编号"].map(cat)
    consume = f.groupby(["药材类别", "月份"])["投料成本"].sum().reset_index(name="月消耗金额")
    raw = inv[inv["库存类型"].str.contains("原料")][["月份", "物料或成品类别", "期末金额"]] \
        .rename(columns={"物料或成品类别": "药材类别", "期末金额": "期末原料库存"})
    cov = consume.merge(raw, on=["药材类别", "月份"], how="left")
    cov["期末原料库存"] = _num(cov["期末原料库存"]).fillna(0)
    cov["备料覆盖率"] = (cov["期末原料库存"] / cov["月消耗金额"].replace(0, np.nan)).round(3)
    # 各类别自身常态基准（中位月供给）→ 相对偏离判异常
    base = cov.groupby("药材类别")["备料覆盖率"].transform("median")
    cov["类别基准覆盖率"] = base.round(3)
    cov["相对覆盖率"] = (cov["备料覆盖率"] / base.replace(0, np.nan)).round(3)
    cov["备料状态"] = np.where(cov["相对覆盖率"] < SHORTAGE_REL, "缺料风险",
                              np.where(cov["相对覆盖率"] > OVERSTOCK_REL, "积压", "正常"))
    cov["是否贵细"] = (cov["药材类别"] == "贵细药材").map({True: "是", False: "否"})
    return cov.sort_values(["药材类别", "月份"])


# ============ 主题4：客户价值 × 信用风险矩阵 ============
def build_customer_value_risk(sales_profile, risk_score):
    v = sales_profile[["客户编号", "客户名称", "客户类型", "累计毛利", "客户分群"]].copy()
    r = risk_score[["客户编号", "坏账概率", "信用评分", "风险等级", "剩余应收"]]
    m = v.merge(r, on="客户编号", how="inner")
    m["毛利贡献占比"] = m["累计毛利"] / m["累计毛利"].sum()
    val_hi = m["累计毛利"] >= m["累计毛利"].median()
    risk_hi = m["坏账概率"] >= m["坏账概率"].median()
    m["象限"] = np.select(
        [val_hi & ~risk_hi, val_hi & risk_hi, ~val_hi & ~risk_hi, ~val_hi & risk_hi],
        ["高价值低风险(核心)", "高价值高风险(攻坚)", "低价值低风险(维持)", "低价值高风险(收缩)"],
        default="未分类")
    strat = {"高价值低风险(核心)": "优先资源/提额扩销/会员深耕",
             "高价值高风险(攻坚)": "保销售但收紧账期/要担保/控敞口",
             "低价值低风险(维持)": "标准服务/自动化运营",
             "低价值高风险(收缩)": "降授信/预付或现结/逐步收缩"}
    m["建议策略"] = m["象限"].map(strat)
    return m.sort_values("累计毛利", ascending=False)


# ============ 主题5+7：供应链风险传导 → 收入暴露（图谱多跳）============
def _build_chain_index(edges, sale):
    """从 graph_edges 基础边拼接：供应商→药材→成品→客户 邻接索引。"""
    e = edges
    supply = e[e["edge_type"] == "供应"]          # 供应商→药材
    contain = e[e["edge_type"] == "配方含"]        # 成品→药材
    buy = e[e["edge_type"] == "购买"]              # 客户→成品

    sup_mats = defaultdict(set); mat_sups = defaultdict(set)
    for _, r in supply.iterrows():
        sup_mats[r["from_id"]].add(r["to_id"]); mat_sups[r["to_id"]].add(r["from_id"])
    mat_prods = defaultdict(set)
    for _, r in contain.iterrows():
        mat_prods[r["to_id"]].add(r["from_id"])   # 药材→其所在成品
    prod_custs = defaultdict(set); prod_rev = defaultdict(float)
    for _, r in buy.iterrows():
        prod_custs[r["to_id"]].add(r["from_id"])
        prod_rev[r["to_id"]] += float(r["金额"] or 0)
    # 成品收入兜底用销售明细
    rev_by_prod = sale.groupby("成品编号")["销售金额"].sum().to_dict()
    for p, v in rev_by_prod.items():
        prod_rev.setdefault(p, v)
    return dict(sup_mats=sup_mats, mat_sups=mat_sups, mat_prods=mat_prods,
               prod_custs=prod_custs, prod_rev=prod_rev)


def build_supply_exposure(edges, sale, matmaster, prodmaster, risk_supplier):
    idx = _build_chain_index(edges, sale)
    total_rev = sale["销售金额"].sum()
    prod_name = prodmaster.set_index("成品编号")["成品名称"]
    mat_name = matmaster.set_index("中药材编号")["中药材名称"]
    sup_risk = risk_supplier.set_index("供应商编号") if not risk_supplier.empty else pd.DataFrame()
    rows = []

    def expose_from_materials(mats):
        prods = set().union(*[idx["mat_prods"].get(m, set()) for m in mats]) if mats else set()
        custs = set().union(*[idx["prod_custs"].get(p, set()) for p in prods]) if prods else set()
        rev = sum(idx["prod_rev"].get(p, 0.0) for p in prods)
        return prods, custs, rev

    # 起点A：高风险/独家供应商（供应商→药材→成品→客户）。
    # 断供暴露仅计「单源药材」（无备选供应），可替代药材不构成真实断供风险——避免高估。
    if not sup_risk.empty:
        for sid, s in sup_risk.iterrows():
            if not (s.get("风险等级") == "高" or s.get("是否独家稀缺供应") == "是"):
                continue
            mats = idx["sup_mats"].get(sid, set())
            sole = {m for m in mats if len(idx["mat_sups"].get(m, set())) <= 1}
            prods, custs, rev = expose_from_materials(sole)
            rows.append({"起点类型": "供应商", "起点": s.get("供应商名称", sid), "起点编号": sid,
                         "风险等级": s.get("风险等级", ""), "涉及药材数": len(mats),
                         "独家药材数": len(sole), "受影响成品数": len(prods), "受影响客户数": len(custs),
                         "收入暴露": round(rev, 2), "收入暴露占比": round(rev / total_rev, 4),
                         "受影响成品": "、".join(sorted(prod_name.get(p, p) for p in prods)[:6])})
    # 起点B：贵细药材（药材→成品→客户）
    guixi = matmaster[matmaster["是否贵细稀缺"] == "是"]["中药材编号"]
    for mid in guixi:
        prods, custs, rev = expose_from_materials({mid})
        if not prods:
            continue
        nsup = len(idx["mat_sups"].get(mid, set()))
        rows.append({"起点类型": "贵细药材", "起点": mat_name.get(mid, mid), "起点编号": mid,
                     "风险等级": "独家" if nsup <= 1 else f"{nsup}家供应",
                     "涉及药材数": 1, "受影响成品数": len(prods), "受影响客户数": len(custs),
                     "收入暴露": round(rev, 2), "收入暴露占比": round(rev / total_rev, 4),
                     "受影响成品": "、".join(sorted(prod_name.get(p, p) for p in prods)[:6])})
    df = pd.DataFrame(rows).sort_values("收入暴露", ascending=False)
    return df


# ============ 主题3：CCC 三域协同（识别资金双杀组合）============
def build_ccc_synergy(sale, collect, risk_score):
    # 客户级 DSO（平均回款延迟+信用期近似），品类级隐含 DIO（成品周转），合并风险
    cust_dso = collect.groupby("客户编号")["回款延迟天数"].mean().rename("回款延迟")
    cv = sale.groupby("客户编号").agg(销售额=("销售金额", "sum"),
                                    主类=("功能类别", lambda s: s.mode().iloc[0] if len(s.mode()) else "")).reset_index()
    cv = cv.merge(cust_dso, on="客户编号", how="left")
    cv = cv.merge(risk_score[["客户编号", "客户名称", "坏账概率", "授信占用率"]], on="客户编号", how="left")
    # 资金双杀分：高回款延迟 × 高坏账概率 × 高占用
    for c in ["回款延迟", "坏账概率", "授信占用率"]:
        r = cv[c].rank(pct=True)
        cv[c + "_r"] = r
    cv["资金压力分"] = (cv["回款延迟_r"] * 0.4 + cv["坏账概率_r"] * 0.35 + cv["授信占用率_r"] * 0.25).round(3)
    return cv.sort_values("资金压力分", ascending=False)


# ============ What-if 情景模拟 ============
def scenario_simulation(ct, cvr, expo, fin, sale, prodmaster):
    rows = []
    total_rev = sale["销售金额"].sum()
    base_margin = fin["毛利率"].astype(float).mean()

    # 情景1：牛黄价格 +50%（沿用注入冲击量级），传导到含牛黄成品单位成本→毛利
    nh_prods = ct[ct["含牛黄"]]["成品编号"].unique()
    sub = ct[ct["成品编号"].isin(nh_prods)]
    # 牛黄成本占总成本比 × 涨幅 → 单位成本上升；毛利率下降 = 牛黄成本占售价比 × 涨幅
    nh_cost = sub.groupby("成品编号")["牛黄投料成本"].sum().sum()
    prod_cost = sub.groupby("成品编号")["总投料成本"].sum().sum()
    nh_rev = sale[sale["成品编号"].isin(nh_prods)]["销售金额"].sum()
    shock = 0.5
    margin_hit = (nh_cost * shock) / max(nh_rev, 1)   # 毛利率绝对下降(pct)
    rows.append({"情景": "牛黄价格+50%", "冲击参数": "牛黄price×1.5",
                 "影响范围": f"{len(nh_prods)}个含牛黄成品",
                 "毛利影响": round(-nh_cost * shock, 2), "毛利率影响pct": round(-margin_hit, 4),
                 "收入影响": 0.0, "收入暴露": round(nh_rev, 2),
                 "CCC影响天": 0.0, "敏感度": round(margin_hit / shock, 4),
                 "建议": "调价/锁价/战略储备牛黄/配方评估"})

    # 情景2：最大暴露独家供应商断供 → 受影响成品停产、收入暴露
    sup_expo = expo[expo["起点类型"] == "供应商"]
    if not sup_expo.empty:
        top = sup_expo.iloc[0]
        # 断供→受影响成品收入按 50% 受损（假设备货缓冲），CCC 原料段拉长
        loss = top["收入暴露"] * 0.5
        rows.append({"情景": f"独家供应商断供({top['起点']})", "冲击参数": "断供3个月",
                     "影响范围": f"{int(top['受影响成品数'])}成品/{int(top['受影响客户数'])}客户",
                     "毛利影响": round(-loss * base_margin, 2), "毛利率影响pct": 0.0,
                     "收入影响": round(-loss, 2), "收入暴露": round(top["收入暴露"], 2),
                     "CCC影响天": 15.0, "敏感度": round(top["收入暴露占比"], 4),
                     "建议": "备选供应商+安全库存+贵细应急预案"})

    # 情景3：Top1 客户流失 → 收入/毛利损失、DSO 改善（高占用客户离开）
    if not cvr.empty:
        t1 = cvr.iloc[0]
        rev1 = sale[sale["客户编号"] == t1["客户编号"]]["销售金额"].sum()
        gp1 = t1["累计毛利"]
        rows.append({"情景": f"Top1客户流失({t1['客户名称']})", "冲击参数": "客户流失100%",
                     "影响范围": "单一最大客户", "毛利影响": round(-gp1, 2), "毛利率影响pct": 0.0,
                     "收入影响": round(-rev1, 2), "收入暴露": round(rev1, 2),
                     "CCC影响天": -3.0, "敏感度": round(rev1 / total_rev, 4),
                     "建议": "中长尾客户分散依赖/关键客户保级"})
    return pd.DataFrame(rows)


# ============ 洞察 ============
def make_insights(ct, cov, cvr, expo, syn, scen):
    ins = []
    # 成本传导
    nh = ct[ct["含牛黄"]]
    if not nh.empty:
        erosion = nh["毛利侵蚀额"].sum()
        worst = nh.loc[nh["毛利侵蚀额"].idxmin()] if nh["毛利侵蚀额"].min() < 0 else None
        elas = nh["传导弹性"].dropna().median()
        ins.append((f"牛黄价格冲击({C.GUIXI_SHOCK_MONTH} +55%)经 BOM 传导至 {nh['成品编号'].nunique()} 个含牛黄成品，"
                    f"累计毛利侵蚀约 {abs(erosion):,.0f} 元，中位传导弹性 {elas:.2f}。",
                    "对安宫牛黄丸等核心品调价/锁价、战略储备牛黄、评估配方（联动 02/03/04）。",
                    "red" if abs(erosion) > 1e5 else "yellow"))
    # 备料
    short = cov[cov["备料状态"] == "缺料风险"]
    if len(short):
        gx_short = short[short["是否贵细"] == "是"]
        ins.append((f"备料覆盖率<1 的(类别×月) {len(short)} 处，其中贵细 {len(gx_short)} 处。",
                    "旺季前对缺料类别提前采购，贵细按安全库存备货，避免停产（联动 03）。",
                    "yellow"))
    # 客户价值风险
    hv_hr = cvr[cvr["象限"] == "高价值高风险(攻坚)"]
    if len(hv_hr):
        gp = hv_hr["累计毛利"].sum() / cvr["累计毛利"].sum()
        ins.append((f"高价值高风险客户 {len(hv_hr)} 家，贡献 {gp:.1%} 毛利但坏账概率偏高。",
                    "保销售同时收紧账期/要担保/控敞口，专人盯防（联动 05）。", "yellow"))
    # 供应链暴露
    if not expo.empty:
        top = expo.iloc[0]
        ins.append((f"最大供应链暴露源「{top['起点']}」({top['起点类型']})波及 {int(top['受影响成品数'])} 成品、"
                    f"收入暴露 {top['收入暴露']:,.0f} 元（占 {top['收入暴露占比']:.1%}）。",
                    "对独家/高风险源建立备选供应与安全库存，纳入断供预案。",
                    "red" if top["收入暴露占比"] > 0.1 else "yellow"))
    # 资金双杀
    dual = syn.head(10)
    ins.append((f"资金压力 Top10 客户（高回款延迟×高坏账×高占用）合计应收占用显著。",
                "对其优先催收+收紧账期，改善 DSO 与 CCC（联动 04/05）。", "info"))
    # 情景
    if not scen.empty:
        s2 = scen[scen["情景"].str.contains("断供")]
        if len(s2):
            ins.append((f"What-if：{s2.iloc[0]['情景']} 将冲击收入约 {abs(s2.iloc[0]['收入影响']):,.0f} 元。",
                        "据敏感度排序优先处置高暴露链路。", "info"))
    return ins


# ============ 报告 ============
def build_report(ct, cov, cvr, expo, syn, scen, fin):
    rep = Report("跨域联动交叉分析报告", f"达仁堂 · 销售×采购×财务×风险 · 至 {C.T0}")
    nh = ct[ct["含牛黄"]]
    ins = make_insights(ct, cov, cvr, expo, syn, scen)
    max_expo = expo['收入暴露占比'].max() if not expo.empty else 0
    rep.kpi_cards([
        {"label": "含牛黄成品数", "value": f"{nh['成品编号'].nunique()}"},
        {"label": "牛黄冲击毛利侵蚀(元)", "value": f"{abs(nh['毛利侵蚀额'].sum()):,.0f}", "level": "yellow"},
        {"label": "缺料风险(类别×月)", "value": f"{(cov['备料状态']=='缺料风险').sum()}"},
        {"label": "高价值高风险客户", "value": f"{(cvr['象限']=='高价值高风险(攻坚)').sum()}",
         "level": "yellow" if (cvr['象限']=='高价值高风险(攻坚)').sum() > 0 else "green"},
        {"label": "最大供应链暴露占比", "value": f"{max_expo:.1%}" if not expo.empty else "—",
         "level": "red" if max_expo > 0.1 else ("yellow" if max_expo > 0.05 else "green")},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])

    # 1 成本传导
    rep.section("一、贵细药材成本传导 → 毛利侵蚀",
                f"牛黄价格冲击({C.GUIXI_SHOCK_MONTH})经 BOM 折算传导到含牛黄成品的单位成本与毛利率。")
    if not nh.empty:
        piv = nh.groupby("月份").agg(单位药材成本=("单位药材成本", "mean"),
                                    价格指数=("价格指数", "mean"), 毛利率=("毛利率", "mean")).reset_index()
        fig, ax = plt.subplots(figsize=(9, 3))
        ax2 = ax.twinx()
        ax.plot(piv["月份"], piv["价格指数"], color="#e74c3c", marker="o", ms=3, label="牛黄价格指数")
        ax.plot(piv["月份"], piv["单位药材成本"] / piv["单位药材成本"].iloc[0] * 100,
                color="#f39c12", marker="s", ms=3, label="单位药材成本(指数化)")
        ax2.plot(piv["月份"], piv["毛利率"], color="#27ae60", lw=2, label="毛利率(右)")
        ax.axvline(list(piv["月份"]).index(C.GUIXI_SHOCK_MONTH) if C.GUIXI_SHOCK_MONTH in list(piv["月份"]) else 0,
                   color="#888", ls="--", lw=.8)
        step = max(1, len(piv) // 12); ax.set_xticks(range(0, len(piv), step))
        ax.set_xticklabels(piv["月份"][::step], rotation=45, fontsize=7)
        ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="upper right")
        rep.chart(fig, "价格↑→单位成本↑→毛利率↓ 的传导链（虚线为冲击月）。")
    rep.close_section()

    # 2 备料覆盖
    rep.section("二、采购-生产-销售备料覆盖",
                "备料覆盖率=期末原料库存/当月消耗（月供给）；按各类别自身常态基准判相对异常（精益备货稳态≈0.4 月）。")
    latest = cov[cov["月份"] == cov["月份"].max()].sort_values("相对覆盖率")
    rep.table(latest[["药材类别", "月份", "月消耗金额", "期末原料库存", "备料覆盖率",
                      "类别基准覆盖率", "相对覆盖率", "备料状态"]], float_fmt="{:,.2f}")
    rep.close_section()

    # 3 客户价值×风险矩阵
    rep.section("三、客户价值 × 信用风险矩阵", "横轴累计毛利、纵轴坏账概率；四象限差异化策略。")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cmap = {"高价值低风险(核心)": "#27ae60", "高价值高风险(攻坚)": "#e74c3c",
            "低价值低风险(维持)": "#2c7be5", "低价值高风险(收缩)": "#f39c12"}
    for q, c in cmap.items():
        d = cvr[cvr["象限"] == q]
        ax.scatter(d["累计毛利"], d["坏账概率"], s=18, c=c, alpha=.7, label=q)
    ax.axvline(cvr["累计毛利"].median(), color="#aaa", ls="--", lw=.6)
    ax.axhline(cvr["坏账概率"].median(), color="#aaa", ls="--", lw=.6)
    ax.set_xlabel("累计毛利(元)"); ax.set_ylabel("坏账概率"); ax.legend(fontsize=7)
    rep.chart(fig, "客户价值-风险四象限。")
    qt = cvr.groupby("象限").agg(客户数=("客户编号", "count"), 毛利合计=("累计毛利", "sum"),
                                平均坏账概率=("坏账概率", "mean")).reset_index()
    rep.table(qt, float_fmt="{:,.2f}")
    rep.close_section()

    # 4 供应链风险传导
    rep.section("四、供应链风险传导 → 收入暴露（图谱多跳：供应商→药材→成品→客户）")
    show = expo.head(10)[["起点类型", "起点", "风险等级", "独家药材数", "受影响成品数", "受影响客户数",
                          "收入暴露", "收入暴露占比", "受影响成品"]]
    rep.table(show, float_fmt="{:,.2f}")
    rep.close_section()

    # 5 CCC 协同 / 资金双杀
    rep.section("五、CCC 三域协同：资金压力客户", "高回款延迟×高坏账概率×高授信占用 → 资金双杀组合。")
    rep.table(syn.head(10)[["客户名称", "主类", "回款延迟", "坏账概率", "授信占用率", "资金压力分"]],
              float_fmt="{:,.3f}")
    rep.close_section()

    # 6 净头寸 → 现金流
    rep.section("六、应收应付净头寸 → 经营现金流联动")
    fig, ax = plt.subplots(figsize=(9, 3))
    x = fin["月份"]; step = max(1, len(x) // 12)
    ax.bar(x, _num(fin["应收应付净头寸"]), color="#2c7be5", alpha=.6, label="应收应付净头寸")
    ax2 = ax.twinx(); ax2.plot(x, _num(fin["经营活动现金流"]), color="#e74c3c", lw=1.5, label="经营现金流(右)")
    ax.set_xticks(x[::step]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="upper right")
    rep.chart(fig, "净头寸扩大常领先经营现金流走弱——提前调度资金。")
    rep.close_section()

    # 7 情景模拟
    rep.section("七、情景模拟（What-if）", "参数化冲击经 BOM/图谱推演对毛利/收入/CCC 的影响与敏感度。")
    rep.table(scen[["情景", "影响范围", "毛利影响", "收入影响", "CCC影响天", "敏感度", "建议"]],
              float_fmt="{:,.2f}")
    rep.close_section()

    # 8 联动洞察
    rep.section("八、联动洞察与决策建议（跨域）")
    rep.insights(ins)
    rep.close_section()
    rep.appendix([
        ("数据来源", "消费 02–05 结论 CSV + 投料/BOM/库存/图谱 graph_edges（不重复造单域指标）"),
        ("口径", "成本传导经 投料×BOM 折算单位药材成本；备料覆盖率=期末原料库存/月消耗，按类别自身基准判相对异常；供应链暴露限独家药材避免重复计数"),
        ("方法", "传导弹性 log-log 回归；多跳图谱遍历 供应商→药材→成品→客户；What-if 参数化冲击经 BOM/图谱推演敏感度"),
    ])
    return rep


def main():
    feed = load_table("投料明细表")
    prod_order = load_table("生产订单表")
    price_index = load_table("中药材价格指数表")
    sale = load_table("销售订单明细表")
    collect = load_table("历史回款记录表")
    inv = load_table("库存月度表")
    matmaster = load_table("中药材主数据表")
    prodmaster = load_table("成品主数据表")
    edges = load_graph_edges()
    fin = load_output("finance_monthly_summary")
    sales_profile = load_output("sales_customer_profile")
    risk_score = load_output("risk_customer_score")
    risk_supplier = load_output("risk_supplier_score")

    print("[1/4] 成本传导 + 备料覆盖 ...")
    ct = build_cost_transmission(feed, prod_order, price_index, sale)
    cov = build_material_coverage(feed, inv, matmaster)

    print("[2/4] 客户价值×风险 + 供应链暴露(图谱多跳) + CCC协同 ...")
    cvr = build_customer_value_risk(sales_profile, risk_score)
    expo = build_supply_exposure(edges, sale, matmaster, prodmaster, risk_supplier)
    syn = build_ccc_synergy(sale, collect, risk_score)

    print("[3/4] 情景模拟 + 写结论 CSV ...")
    scen = scenario_simulation(ct, cvr, expo, fin, sale, prodmaster)
    save_output(ct[["成品编号", "成品名称", "月份", "贵细成本占比", "价格指数", "单位药材成本",
                    "毛利率", "毛利侵蚀额", "传导弹性", "含牛黄"]].round(4), "cross_cost_transmission.csv")
    save_output(cov.round(4), "cross_material_coverage.csv")
    save_output(cvr[["客户编号", "客户名称", "客户类型", "累计毛利", "毛利贡献占比", "坏账概率",
                     "风险等级", "象限", "建议策略"]].round(6), "cross_customer_value_risk.csv")
    save_output(expo.round(4), "cross_supply_exposure.csv")
    save_output(scen.round(4), "cross_scenario_sim.csv")

    print("[4/4] 生成 HTML 报告 ...")
    path = build_report(ct, cov, cvr, expo, syn, scen, fin).save("cross_domain_report.html")

    # 自检
    nh_prod = ct[ct["含牛黄"]]["成品编号"].nunique()
    print(f"  含牛黄成品={nh_prod}（应≥1，冲击可传导）"
          f"{'✅' if nh_prod >= 1 else '❌ 数据未含牛黄'}")
    print(f"  备料缺料处={int((cov['备料状态']=='缺料风险').sum())}，"
          f"高价值高风险客户={int((cvr['象限']=='高价值高风险(攻坚)').sum())}，"
          f"供应链暴露源={len(expo)}，情景数={len(scen)}")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
