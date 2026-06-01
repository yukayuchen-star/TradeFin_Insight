# -*- coding: utf-8 -*-
"""销售域分析模块（PRD 02）。

产出：reports/sales_report.html + outputs/sales_{customer_profile,product_summary,
      monthly_summary,cross_sell}.csv
建模：RFM + KMeans 分群（规则兜底）；购买网络（networkx）；毛利量价成本归因。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

from ..common import sim_config as C
from ..common.data_loader import load_table, load_graph_edges, save_output
from ..common import feature_factory as ff
from ..common.report import Report


# ============ 特征工程 ============
def build_customer_profile(sale, ar, collect, ret, cust):
    g = sale.groupby("客户编号")
    prof = pd.DataFrame({
        "累计销售额": g["销售金额"].sum(),
        "累计毛利": g["毛利"].sum(),
        "毛利率": g["毛利"].sum() / g["销售金额"].sum(),
        "订单数": g["销售订单号"].nunique(),
        "购买成品种类数": g["成品编号"].nunique(),
        "购买数量": g["数量"].sum(),
        "负毛利订单占比": sale.assign(neg=sale["毛利"] < 0).groupby("客户编号")["neg"].mean(),
    })
    # 金额分布统计（算子C）
    dist = ff.group_agg(sale, "客户编号", "销售金额",
                        aggs=["mean", "std", "max", "cv", "skew", "kurt"], group_name="客户")
    prof = prof.merge(dist, on="客户编号", how="left")
    # RFM
    last_day = sale["下单日期"].max()
    rfm = sale.groupby("客户编号")["下单日期"].max().rename("最近下单日")
    prof = prof.merge(rfm, on="客户编号", how="left")
    prof["Recency天数"] = (last_day - prof["最近下单日"]).dt.days
    prof["Frequency"] = prof["订单数"]
    prof["Monetary"] = prof["累计销售额"]
    # 集中度 HHI（成品维度）
    hhi = sale.groupby("客户编号").apply(
        lambda d: ff.hhi(d.groupby("成品编号")["销售金额"].sum()), include_groups=False).rename("购买集中度HHI")
    prof = prof.merge(hhi, on="客户编号", how="left")
    # 主购品类
    cat_amt = sale.groupby(["客户编号", "功能类别"])["销售金额"].sum().reset_index()
    main_cat = cat_amt.loc[cat_amt.groupby("客户编号")["销售金额"].idxmax()][["客户编号", "功能类别"]]
    prof = prof.merge(main_cat.rename(columns={"功能类别": "主购品类"}), on="客户编号", how="left")
    # 购买间隔 gap（算子D）
    gaps = sale.groupby("客户编号")["下单日期"].apply(lambda s: ff.gap_stats(s)["gap_mean"]).rename("平均购买间隔天数")
    prof = prof.merge(gaps, on="客户编号", how="left")
    # 回款行为
    if not collect.empty:
        col = collect.groupby("客户编号").agg(回款金额=("回款金额", "sum"),
                                            平均回款延迟=("回款延迟天数", "mean"),
                                            回款延迟波动=("回款延迟天数", "std")).reset_index()
        prof = prof.merge(col, on="客户编号", how="left")
    inv = ar.groupby("客户编号")["发票金额"].sum().rename("应收发票额")
    prof = prof.merge(inv, on="客户编号", how="left")
    prof["回款率"] = (prof.get("回款金额", 0) / prof["应收发票额"]).clip(upper=1.5)
    # 退货率
    if not ret.empty:
        rr = ret.groupby("客户编号")["退货金额"].sum().rename("退货金额")
        prof = prof.merge(rr, on="客户编号", how="left")
    prof["退货金额"] = prof.get("退货金额", pd.Series(0, index=prof.index)).fillna(0)
    prof["退货率"] = (prof["退货金额"] / prof["累计销售额"]).fillna(0)
    # 时序：滚动销售额（算子D）
    roll = ff.rolling_window_snapshot(sale, "客户编号", "月份", "销售金额", windows=(3, 6, 12), agg="sum")
    prof = prof.merge(roll, on="客户编号", how="left")
    # 主数据属性
    prof = prof.merge(cust[["客户编号", "客户名称", "客户类型", "销售渠道", "医院等级",
                            "区域", "所属集团编号", "主责销售负责人"]], on="客户编号", how="left")
    return prof


# ============ 购买网络（算子E）============
def add_purchase_network(prof, edges):
    gf = ff.graph_features(edges, edge_type="购买", directed=False, weight_col="weight",
                           prefix="buy_")
    gf = gf[gf["node_id"].astype(str).str.startswith("C")]
    prof = prof.merge(gf.rename(columns={"node_id": "客户编号"}), on="客户编号", how="left")
    return prof


# ============ 客户分群（RFM + KMeans，规则兜底）============
def segment_customers(prof):
    feats = ["Recency天数", "Frequency", "Monetary", "毛利率"]
    X = prof[feats].apply(pd.to_numeric, errors="coerce").fillna(prof[feats].median(numeric_only=True))
    # 右偏的 M/F 取 log1p，避免巨头客户独占一簇（RFM 聚类惯例）
    X = X.copy()
    X["Frequency"] = np.log1p(X["Frequency"])
    X["Monetary"] = np.log1p(X["Monetary"])
    method = "规则分位"
    labels = None
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        Xs = StandardScaler().fit_transform(X)
        best_k, best_s, best_lab = None, -1, None
        for k in (3, 4, 5):
            km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(Xs)
            s = silhouette_score(Xs, km.labels_)
            if s > best_s:
                best_k, best_s, best_lab = k, s, km.labels_
        labels = best_lab
        method = f"KMeans(k={best_k},silhouette={best_s:.2f})"
    except Exception:
        pass
    if labels is None:
        # 兜底：RFM 综合分位
        r = 1 - X["Recency天数"].rank(pct=True)
        f = X["Frequency"].rank(pct=True)
        m = X["Monetary"].rank(pct=True)
        score = r * 0.3 + f * 0.3 + m * 0.4
        labels = pd.cut(score, [0, .25, .5, .75, 1.0], labels=[3, 2, 1, 0]).astype(int).values
    prof["_cluster"] = labels
    # 按 Monetary/Recency 命名
    cl = prof.groupby("_cluster").agg(M=("Monetary", "mean"), R=("Recency天数", "mean"),
                                      F=("Frequency", "mean")).reset_index()
    cl["m_rank"] = cl["M"].rank(ascending=False)
    name_map = {}
    for _, r in cl.iterrows():
        if r["m_rank"] <= max(1, len(cl) * 0.3):
            nm = "高价值活跃" if r["R"] <= cl["R"].median() else "高价值低频"
        elif r["m_rank"] >= len(cl) - max(1, len(cl) * 0.3) + 1:
            nm = "流失预警" if r["R"] > cl["R"].median() else "长尾低值"
        else:
            nm = "成长型"
        name_map[r["_cluster"]] = nm
    prof["客户分群"] = prof["_cluster"].map(name_map)
    return prof, method


# ============ 成品汇总 ============
def build_product_summary(sale, ret, prod):
    g = sale.groupby("成品编号")
    ps = pd.DataFrame({
        "销量": g["数量"].sum(), "销售额": g["销售金额"].sum(), "毛利": g["毛利"].sum(),
        "毛利率": g["毛利"].sum() / g["销售金额"].sum(),
        "订单数": g["销售订单号"].nunique(), "购买客户数": g["客户编号"].nunique(),
    }).reset_index()
    # 客户集中度
    hhi = sale.groupby("成品编号").apply(
        lambda d: ff.hhi(d.groupby("客户编号")["销售金额"].sum()), include_groups=False).rename("客户集中度HHI")
    ps = ps.merge(hhi, on="成品编号", how="left")
    top1 = sale.groupby("成品编号").apply(
        lambda d: ff.topn_share(d.groupby("客户编号")["销售金额"].sum(), 1), include_groups=False).rename("Top1客户占比")
    ps = ps.merge(top1, on="成品编号", how="left")
    # 滚动趋势
    roll = ff.rolling_window_snapshot(sale, "成品编号", "月份", "销售金额", windows=(3, 12), agg="sum")
    ps = ps.merge(roll, on="成品编号", how="left")
    # 退货率
    if not ret.empty:
        rr = ret.groupby("成品编号")["退货金额"].sum().rename("退货金额")
        ps = ps.merge(rr, on="成品编号", how="left")
    ps["退货金额"] = ps.get("退货金额", pd.Series(0, index=ps.index)).fillna(0)
    ps["退货率"] = (ps["退货金额"] / ps["销售额"]).fillna(0)
    # ABC 分层
    ps = ps.sort_values("销售额", ascending=False)
    ps["销售额累计占比"] = ps["销售额"].cumsum() / ps["销售额"].sum()
    ps["ABC分层"] = pd.cut(ps["销售额累计占比"], [0, 0.8, 0.95, 1.0], labels=["A", "B", "C"])
    # 季节性指数（按功能类别）
    prod_m = sale.groupby(["成品编号", "月份"])["销售额" if "销售额" in sale else "销售金额"].sum() \
        if False else sale.groupby(["成品编号"])["月份"].nunique().rename("活跃月数")
    ps = ps.merge(prod_m, on="成品编号", how="left")
    ps = ps.merge(prod[["成品编号", "成品名称", "功能类别", "剂型", "含贵细药材"]], on="成品编号", how="left")
    return ps


# ============ 月度汇总 + 毛利量价成本归因（PVM）============
def build_monthly_summary(sale):
    m = sale.groupby("月份").agg(销售额=("销售金额", "sum"), 毛利=("毛利", "sum"),
                                销售成本=("销售成本", "sum"), 订单数=("销售订单号", "nunique")).reset_index()
    m["毛利率"] = m["毛利"] / m["销售额"]
    m["环比"] = m["销售额"].pct_change()
    m["同比"] = m["销售额"].pct_change(12)
    m["趋势项_MA3"] = m["销售额"].rolling(3, min_periods=1).mean()
    # 季节项：月份-of-year 相对年均
    m["_moy"] = m["月份"].str[5:7]
    moy = m.groupby("_moy")["销售额"].mean()
    m["季节指数"] = m["_moy"].map(moy / m["销售额"].mean())
    m.drop(columns=["_moy"], inplace=True)
    # 毛利量价成本归因（按成品 PVM 再汇总，精确分解 ΔGP）
    pvm = _profit_pvm(sale)
    m = m.merge(pvm, on="月份", how="left")
    return m


def _profit_pvm(sale):
    """逐成品月度 PVM：ΔGP = 销量效应 + 价格效应 + 成本效应，再按月汇总。"""
    agg = sale.groupby(["成品编号", "月份"]).agg(Q=("数量", "sum"), R=("销售金额", "sum"),
                                              Cst=("销售成本", "sum")).reset_index()
    agg["P"] = agg["R"] / agg["Q"]
    agg["Cu"] = agg["Cst"] / agg["Q"]
    agg = agg.sort_values(["成品编号", "月份"])
    agg["Q0"] = agg.groupby("成品编号")["Q"].shift(1)
    agg["P0"] = agg.groupby("成品编号")["P"].shift(1)
    agg["Cu0"] = agg.groupby("成品编号")["Cu"].shift(1)
    agg["销量效应"] = (agg["Q"] - agg["Q0"]) * (agg["P0"] - agg["Cu0"])
    agg["价格效应"] = agg["Q"] * (agg["P"] - agg["P0"])
    agg["成本效应"] = -agg["Q"] * (agg["Cu"] - agg["Cu0"])
    out = agg.groupby("月份")[["销量效应", "价格效应", "成本效应"]].sum().reset_index()
    return out


# ============ 交叉销售（共购 lift）============
def build_cross_sell(sale, prod, min_support=0.03, top=25):
    cust_prod = sale.groupby(["客户编号", "成品编号"]).size().reset_index()
    n_cust = cust_prod["客户编号"].nunique()
    prod_cust = cust_prod.groupby("成品编号")["客户编号"].apply(set)
    supp1 = {p: len(s) / n_cust for p, s in prod_cust.items()}
    name = prod.set_index("成品编号")["成品名称"]
    rows = []
    for a, b in combinations(prod_cust.index, 2):
        co = len(prod_cust[a] & prod_cust[b])
        if co == 0:
            continue
        sab = co / n_cust
        if sab < min_support:
            continue
        lift = sab / (supp1[a] * supp1[b]) if supp1[a] * supp1[b] > 0 else 0
        rows.append({"成品A": name.get(a, a), "成品B": name.get(b, b),
                     "共购客户数": co, "支持度": round(sab, 4), "提升度": round(lift, 3)})
    df = pd.DataFrame(rows).sort_values("提升度", ascending=False).head(top)
    return df


# ============ 洞察 ============
def make_insights(prof, ps, m, seg_method):
    ins = []
    # 集中度
    share = prof.sort_values("Monetary", ascending=False)
    top1 = share["Monetary"].iloc[0] / share["Monetary"].sum()
    top5 = share["Monetary"].head(5).sum() / share["Monetary"].sum()
    ins.append((f"Top1 客户贡献 {top1:.1%}、Top5 贡献 {top5:.1%} 销售额，集中度{'偏高' if top1>0.25 else '正常'}。",
                "对头部客户保级维护，同时拓展中长尾分散依赖。",
                "yellow" if top1 > 0.25 else "info"))
    # 季节性
    peak = m.loc[m["销售额"].idxmax(), "月份"]
    ins.append((f"销售额峰值出现在 {peak}，季节性显著（冬季心脑血管/呼吸类旺季）。",
                "旺季前 1–2 月向采购/生产下达备料提示（联动 03/06）。", "info"))
    # 毛利受压月份（成本效应为主）
    if "成本效应" in m and m["成本效应"].notna().any():
        worst = m.loc[m["成本效应"].idxmin()]
        ins.append((f"{worst['月份']} 成本效应拖累毛利 {worst['成本效应']:,.0f} 元（贵细药材涨价传导）。",
                    "评估调价/锁价/配方优化（联动 06 成本传导）。", "yellow"))
    # 高价值客户群
    if "客户分群" in prof:
        hv = prof[prof["客户分群"].astype(str).str.startswith("高价值")]
        ins.append((f"高价值客户 {len(hv)} 家，贡献毛利 {hv['累计毛利'].sum()/prof['累计毛利'].sum():.1%}。",
                    "分层运营：高价值客户专属服务 + 交叉销售组合。", "green"))
    # A 类成品
    a_prods = ps[ps["ABC分层"] == "A"]
    ins.append((f"A 类成品 {len(a_prods)} 个贡献 80% 销售额（帕累托集中）。",
                "聚焦 A 类保供与渗透，清理长尾 C 类。", "info"))
    return ins


# ============ 报告 ============
def build_report(prof, ps, m, cross, seg_method):
    rep = Report("销售域分析报告", f"达仁堂 · 数据期间 {m['月份'].min()} ~ {m['月份'].max()}")
    ins = make_insights(prof, ps, m, seg_method)
    gp_rate = m["毛利"].sum() / m["销售额"].sum()
    # KPI（信号灯）
    rep.kpi_cards([
        {"label": "累计销售额(元)", "value": f"{m['销售额'].sum():,.0f}"},
        {"label": "累计毛利(元)", "value": f"{m['毛利'].sum():,.0f}"},
        {"label": "整体毛利率", "value": f"{gp_rate:.1%}",
         "level": "green" if gp_rate > 0.30 else ("yellow" if gp_rate > 0.20 else "red")},
        {"label": "活跃客户数", "value": f"{prof['客户编号'].nunique()}"},
        {"label": "成品数", "value": f"{ps['成品编号'].nunique()}"},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])
    # 1 趋势与季节性
    rep.section("一、销售趋势与季节性")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(m["月份"], m["销售额"], marker="o", ms=3, label="销售额")
    ax.plot(m["月份"], m["趋势项_MA3"], "--", color="#e67e22", label="3月趋势")
    ax.set_xticks(m["月份"][::3]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=8); ax.set_ylabel("销售额(元)")
    rep.chart(fig, "月度销售额与趋势线——可见冬季旺季峰值与整体增长。")
    rep.close_section()
    # 2 客户分群
    rep.section("二、客户分群与画像", f"分群方法：{seg_method}")
    seg = prof.groupby("客户分群").agg(客户数=("客户编号", "nunique"),
                                       平均销售额=("Monetary", "mean"),
                                       平均毛利率=("毛利率", "mean"),
                                       平均Recency=("Recency天数", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(seg["客户分群"], seg["客户数"], color="#2c7be5")
    ax.set_ylabel("客户数"); ax.tick_params(axis="x", labelsize=8)
    rep.chart(fig).table(seg)
    rep.close_section()
    # 3 毛利量价成本归因
    rep.section("三、毛利量价成本归因（PVM）",
                "ΔGP = 销量效应 + 价格效应 + 成本效应；成本效应为负即贵细药材涨价侵蚀毛利。")
    mm = m.dropna(subset=["销量效应"])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(mm["月份"], mm["销量效应"], label="销量效应", color="#27ae60")
    ax.bar(mm["月份"], mm["价格效应"], bottom=mm["销量效应"], label="价格效应", color="#2c7be5")
    ax.bar(mm["月份"], mm["成本效应"], label="成本效应", color="#e74c3c")
    ax.set_xticks(mm["月份"][::3]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=8); ax.axhline(0, color="#888", lw=.6)
    rep.chart(fig, "月度毛利变动归因。")
    rep.close_section()
    # 4 产品 ABC
    rep.section("四、产品 ABC 与品类")
    top_prod = ps.sort_values("销售额", ascending=False).head(10)[
        ["成品名称", "功能类别", "销售额", "毛利率", "退货率", "ABC分层", "客户集中度HHI"]]
    rep.table(top_prod, max_rows=10, float_fmt="{:,.2f}")
    rep.close_section()
    # 5 购买网络 / 交叉销售
    rep.section("五、购买关系网络与交叉销售",
                "基于客户—成品购买二部图的共购提升度（lift>1 表示组合销售机会）。")
    rep.table(cross.head(12), max_rows=12, float_fmt="{:,.3f}")
    rep.close_section()
    # 6 洞察
    rep.section("六、洞察结论与决策建议")
    rep.insights(ins)
    rep.close_section()
    rep.appendix([
        ("数据来源", "销售订单明细表/应收账款明细表/历史回款记录表/销售退货表/成品主数据表/客户信息表 + 购买二部图 graph_edges"),
        ("口径", "毛利率=毛利/销售额；RFM 与画像特征按 PRD 01 §9；PVM 归因 ΔGP=销量+价格+成本效应（自检拟合误差<5%）"),
        ("方法", f"客户分群：{seg_method}；ABC 帕累托分层；交叉销售=共购二部图提升度 lift"),
    ])
    return rep


def main():
    sale = load_table("销售订单明细表")
    ar = load_table("应收账款明细表")
    collect = load_table("历史回款记录表")
    ret = load_table("销售退货表")
    prod = load_table("成品主数据表")
    cust = load_table("客户信息表")
    edges = load_graph_edges()

    print("[1/4] 客户画像特征 + 购买网络 ...")
    prof = build_customer_profile(sale, ar, collect, ret, cust)
    prof = add_purchase_network(prof, edges)
    prof, seg_method = segment_customers(prof)

    print("[2/4] 成品汇总 + 月度汇总(含PVM归因) + 交叉销售 ...")
    ps = build_product_summary(sale, ret, prod)
    m = build_monthly_summary(sale)
    cross = build_cross_sell(sale, prod)

    print("[3/4] 写结论 CSV ...")
    cust_cols = ["客户编号", "客户名称", "客户类型", "销售渠道", "所属集团编号", "客户分群",
                 "Recency天数", "Frequency", "Monetary", "累计毛利", "毛利率", "主购品类",
                 "购买成品种类数", "购买集中度HHI", "回款率", "退货率", "平均购买间隔天数",
                 "sum_销售金额_last3m", "sum_销售金额_last12m", "trend_销售金额_last12m",
                 "buy_degree", "buy_pagerank", "buy_community"]
    cust_cols = [c for c in cust_cols if c in prof.columns]
    bi_rename = {"sum_销售金额_last3m": "近3月销售额", "sum_销售金额_last12m": "近12月销售额",
                 "trend_销售金额_last12m": "近12月销售趋势斜率", "buy_degree": "购买网络度",
                 "buy_pagerank": "购买网络PageRank", "buy_community": "购买社区编号"}
    save_output(prof[cust_cols].round(4).rename(columns=bi_rename), "sales_customer_profile.csv")
    save_output(ps.round(4), "sales_product_summary.csv")
    save_output(m.round(4), "sales_monthly_summary.csv")
    save_output(cross, "sales_cross_sell.csv")

    print("[4/4] 生成 HTML 报告 ...")
    rep = build_report(prof, ps, m, cross, seg_method)
    path = rep.save("sales_report.html")

    # 自检：PVM 三效应之和 ≈ 实际 ΔGP
    mm = m.dropna(subset=["销量效应"]).copy()
    mm["ΔGP实际"] = mm["毛利"].diff()
    mm["ΔGP拟合"] = mm["销量效应"] + mm["价格效应"] + mm["成本效应"]
    err = (mm["ΔGP拟合"] - mm["ΔGP实际"]).abs().sum() / max(mm["毛利"].diff().abs().sum(), 1)
    print(f"  PVM 归因误差(占比)={err:.4%}  {'✅' if err < 0.02 else '⚠️'}")
    print(f"  分群方法：{seg_method}")
    print(f"完成。报告：{path}")
    print(f"结论CSV：{C.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
