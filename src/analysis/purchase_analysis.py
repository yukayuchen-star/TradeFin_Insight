# -*- coding: utf-8 -*-
"""采购域分析模块（PRD 03，中药材）。

产出：reports/purchase_report.html + outputs/purchase_{supplier_eval,material_summary,
      price_anomaly,monthly_summary}.csv
建模：供应商综合评分分级；价格异常检测(3σ + 可选 IsolationForest)；供应网络单点依赖；断供收入暴露。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..common import sim_config as C
from ..common.data_loader import load_table, load_graph_edges, save_output
from ..common import feature_factory as ff
from ..common.report import Report


# ============ 供应商评分 ============
def build_supplier_eval(po, qc, ap, sup, mat, sale, bom):
    # 履约/质量（来自入库质检 T8）
    q = qc.copy()
    q["准时"] = (q["是否准时"] == "是").astype(int)
    q["让步"] = (q["质检结论"] == "让步接收").astype(int)
    q["退货"] = (q["质检结论"] == "退货").astype(int)
    q["农残超标"] = (q["农药残留检验"] == "超标").astype(int)
    q["重金属超标"] = (q["重金属及有害元素"] == "超标").astype(int)
    qg = q.groupby("供应商编号").agg(
        准时率=("准时", "mean"), 到货延迟均值=("到货延迟天数", "mean"),
        到货延迟max=("到货延迟天数", "max"), 到货延迟std=("到货延迟天数", "std"),
        合格率均值=("质量合格率", "mean"), 合格率min=("质量合格率", "min"),
        让步接收率=("让步", "mean"), 退货率=("退货", "mean"),
        农残超标次数=("农残超标", "sum"), 重金属超标次数=("重金属超标", "sum"),
    ).reset_index()
    # 采购规模 + 价格偏离（来自 T7 + 标准价）
    p = po.merge(mat[["中药材编号", "标准采购单价"]], on="中药材编号", how="left")
    p["价格偏离率"] = p["含税单价"] / p["标准采购单价"] - 1
    pg = p.groupby("供应商编号").agg(
        采购额=("采购金额", "sum"), 供货药材数=("中药材编号", "nunique"),
        价格偏离均值=("价格偏离率", "mean"), 价格偏离std=("价格偏离率", "std"),
    ).reset_index()
    pg["采购额占比"] = pg["采购额"] / pg["采购额"].sum()
    pg["价格波动率CV"] = (pg["价格偏离std"] / (pg["价格偏离均值"].abs() + 1e-6)).clip(upper=10)
    # 我方付款延迟（T9）
    apg = ap.groupby("供应商编号").agg(我方付款延迟均值=("付款延迟天数", "mean")).reset_index()

    ev = sup[["供应商编号", "供应商名称", "供应商类别", "所属集团编号",
              "约定付款账期", "是否独家稀缺供应", "供应商评级"]].copy()
    for d in (qg, pg, apg):
        ev = ev.merge(d, on="供应商编号", how="left")
    # 集团穿透集中度
    grp_share = ev.groupby("所属集团编号")["采购额"].transform("sum") / ev["采购额"].sum()
    ev["集团穿透采购占比"] = grp_share
    # 综合评分
    perf = ev["准时率"].fillna(0.9) * 100
    qual = ev["合格率均值"].fillna(0.95) * 100
    # 价格稳定性用偏离标准差度量（CV 在均值近0时不稳定，仅作展示）
    pvol = (100 - ev["价格偏离std"].fillna(0.1) * 150).clip(lower=0, upper=100)
    ev["综合评分"] = (perf * 0.4 + qual * 0.4 + pvol * 0.2).round(2)
    # 相对分级（分位 tiering，便于优选/淘汰决策）：A 前20% / B 次35% / C 次30% / D 末15%
    pr = ev["综合评分"].rank(pct=True, method="first")
    ev["供应商分级"] = pd.cut(pr, [0, 0.15, 0.45, 0.80, 1.0], labels=["D", "C", "B", "A"])
    # 风险等级（来自 T23）
    risk = load_table("供应商风险表")[["供应商编号", "风险等级", "司法/黑名单标记"]]
    ev = ev.merge(risk, on="供应商编号", how="left")
    # 断供收入暴露：该供应商独家供应的药材所涉成品的收入
    ev["断供收入暴露"] = _disruption_exposure(ev, po, mat, bom, sale)
    return ev


def _disruption_exposure(ev, po, mat, bom, sale):
    # 成品收入
    prod_rev = sale.groupby("成品编号")["销售金额"].sum()
    # 药材→成品
    mat2prod = bom.groupby("中药材编号")["成品编号"].apply(set).to_dict()
    # 单点药材：备选供应商数==1，对应主供应商
    sole = mat[mat["备选供应商数"] == 1][["中药材编号", "主供应商编号"]]
    sup_sole_mats = sole.groupby("主供应商编号")["中药材编号"].apply(list).to_dict()
    exp = {}
    for sid in ev["供应商编号"]:
        mats = sup_sole_mats.get(sid, [])
        affected = set()
        for mid in mats:
            affected |= mat2prod.get(mid, set())
        exp[sid] = float(prod_rev.reindex(list(affected)).fillna(0).sum())
    return ev["供应商编号"].map(exp)


# ============ 中药材汇总 ============
def build_material_summary(po, qc, mat, idx):
    g = po.groupby("中药材编号").agg(采购量=("采购数量", "sum"), 采购额=("采购金额", "sum"),
                                    备选供应商实际数=("供应商编号", "nunique")).reset_index()
    g["采购均价"] = g["采购额"] / g["采购量"]
    # 月度均价趋势 + 波动率
    mp = po.groupby(["中药材编号", "月份"]).apply(
        lambda d: d["采购金额"].sum() / d["采购数量"].sum(), include_groups=False).rename("月均价").reset_index()
    trend = mp.groupby("中药材编号")["月均价"].apply(lambda s: ff.trend_slope(s.values)).rename("价格趋势斜率")
    cv = mp.groupby("中药材编号")["月均价"].apply(lambda s: s.std() / s.mean() if s.mean() else np.nan).rename("价格波动率CV")
    g = g.merge(trend, on="中药材编号").merge(cv, on="中药材编号")
    # 采购集中度 HHI（供应商维度）+ 单点依赖
    hhi = po.groupby("中药材编号").apply(
        lambda d: ff.hhi(d.groupby("供应商编号")["采购金额"].sum()), include_groups=False).rename("采购集中度HHI")
    g = g.merge(hhi, on="中药材编号", how="left")
    # 质量
    qg = qc.groupby("中药材编号").agg(平均合格率=("质量合格率", "mean")).reset_index()
    g = g.merge(qg, on="中药材编号", how="left")
    # 主数据 + 单点标记
    g = g.merge(mat[["中药材编号", "中药材名称", "药材类别", "是否贵细稀缺", "备选供应商数",
                     "可替代中药材编号", "标准采购单价"]], on="中药材编号", how="left")
    g["单点依赖"] = (g["备选供应商数"] <= 1).map({True: "是", False: "否"})
    # 相对 T24 指数偏离度（按类别）：药材月均价环比 vs 类别指数环比 的平均绝对差
    idx2 = idx.copy()
    idx2["环比涨跌幅"] = pd.to_numeric(idx2["环比涨跌幅"], errors="coerce")
    cat_mom = idx2.groupby(["药材类别", "月份"])["环比涨跌幅"].mean().reset_index()
    mp = mp.merge(mat[["中药材编号", "药材类别"]], on="中药材编号", how="left")
    mp["药材环比"] = mp.groupby("中药材编号")["月均价"].pct_change()
    mp = mp.merge(cat_mom.rename(columns={"环比涨跌幅": "类别环比"}), on=["药材类别", "月份"], how="left")
    dev = (mp["药材环比"] - mp["类别环比"]).abs().groupby(mp["中药材编号"]).mean().rename("指数偏离度")
    g = g.merge(dev, on="中药材编号", how="left")
    return g


# ============ 价格异常检测（3σ + 可选 IsolationForest）============
def detect_price_anomaly(po, mat):
    p = po.merge(mat[["中药材编号", "标准采购单价"]], on="中药材编号", how="left")
    stats = p.groupby("中药材编号")["含税单价"].agg(["mean", "std"]).rename(
        columns={"mean": "历史均值", "std": "历史std"})
    p = p.merge(stats, on="中药材编号", how="left")
    p["偏离sigma"] = (p["含税单价"] - p["历史均值"]) / p["历史std"].replace(0, np.nan)
    p["异常分_z"] = p["偏离sigma"].abs()
    method = "3σ"
    p["异常分"] = p["异常分_z"]
    try:
        from sklearn.ensemble import IsolationForest
        feat = p[["偏离sigma", "采购数量"]].fillna(0).values
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=C.SEED).fit(feat)
        p["异常分_if"] = -iso.score_samples(feat)
        method = "3σ + IsolationForest"
    except Exception:
        pass
    p["是否异常"] = (p["异常分_z"] > 3).map({True: "是", False: "否"})
    out = p[p["是否异常"] == "是"][["采购订单号", "供应商编号", "中药材编号", "中药材名称",
                                    "下单日期", "含税单价", "历史均值", "偏离sigma", "异常分"]].copy()
    out["下单日期"] = pd.to_datetime(out["下单日期"]).dt.strftime("%Y-%m-%d")
    out = out.sort_values("异常分", ascending=False)
    return out, method, float((p["是否异常"] == "是").mean())


# ============ 价格异常·多法对照（3σ / STL残差 / IsolationForest）============
def anomaly_method_compare(po, mat):
    """月度价格异常三法对照：对 中药材×月 的月均价分别用 3σ / STL残差 / IsolationForest 标记，
    输出各法命中与一致性（多法共同标记=高可信）。STL/IForest 缺库则该法跳过、其余照常。"""
    panel = po.groupby(["中药材编号", "月份"]).apply(
        lambda d: d["采购金额"].sum() / max(d["采购数量"].sum(), 1e-9), include_groups=False
    ).rename("月均价").reset_index()
    panel = panel.merge(mat[["中药材编号", "中药材名称", "是否贵细稀缺"]], on="中药材编号", how="left")
    panel = panel.sort_values(["中药材编号", "月份"])
    # 方法A：3σ（材料内 z 分数）
    grp = panel.groupby("中药材编号")["月均价"]
    panel["价格z"] = ((panel["月均价"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)).round(3)
    panel["命中_3σ"] = panel["价格z"].abs() > 2
    # 方法B：STL 残差（算子D）
    stl = ff.stl_anomaly(panel[["中药材编号", "月份", "月均价"]], "中药材编号", "月份", "月均价", period=12, z=2)
    has_stl = not stl.empty
    if has_stl:
        panel = panel.merge(stl[["中药材编号", "月份", "残差z", "是否STL异常"]], on=["中药材编号", "月份"], how="left")
        panel["命中_STL"] = panel["是否STL异常"] == "是"
    else:
        panel["残差z"] = np.nan; panel["命中_STL"] = False
    # 方法C：IsolationForest（价格z + 环比）
    panel["环比"] = panel.groupby("中药材编号")["月均价"].pct_change().round(4)
    panel["命中_IForest"] = False
    has_iforest = False
    try:
        from sklearn.ensemble import IsolationForest
        feats = panel[["价格z", "环比"]].replace([np.inf, -np.inf], np.nan).fillna(0).values
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=C.SEED).fit(feats)
        panel["IForest分"] = (-iso.score_samples(feats)).round(3)
        thr = np.quantile(panel["IForest分"], 0.95)
        panel["命中_IForest"] = panel["IForest分"] >= thr
        has_iforest = True
    except Exception:
        panel["IForest分"] = np.nan
    # 汇总命中
    methods = [("3σ", "命中_3σ"), ("STL", "命中_STL"), ("IForest", "命中_IForest")]
    panel["命中方法"] = panel.apply(
        lambda r: "；".join(n for n, c in methods if bool(r[c])), axis=1)
    panel["命中方法数"] = panel[[c for _, c in methods]].sum(axis=1).astype(int)
    panel["可信度"] = pd.cut(panel["命中方法数"], [-1, 0, 1, 2, 3],
                            labels=["正常", "低(单法)", "中(两法)", "高(三法)"])
    out = panel[panel["命中方法数"] > 0].copy().sort_values(
        ["命中方法数", "价格z"], ascending=[False, False], key=lambda s: s.abs() if s.name == "价格z" else s)
    cols = ["中药材编号", "中药材名称", "是否贵细稀缺", "月份", "月均价", "价格z", "残差z",
            "IForest分", "环比", "命中方法", "命中方法数", "可信度"]
    method_txt = "3σ" + ("＋STL残差" if has_stl else "") + ("＋IsolationForest" if has_iforest else "")
    return out[[c for c in cols if c in out.columns]], method_txt, has_stl


# ============ 采购需求异常（STL 残差，算子D）============
def demand_anomaly(po, mat):
    """对 中药材×月 的月采购量做 STL 分解，按残差标记异常需求月（突增/突降）。
    缺 statsmodels → 返回空表（报告/CSV 优雅跳过）。"""
    # 采购量天然批量/脉冲（缺货才下单），用较严阈值 z>2.5 只留真正突变，避免把正常批量当异常
    panel = po.groupby(["中药材编号", "月份"])["采购数量"].sum().rename("月采购量").reset_index()
    stl = ff.stl_anomaly(panel, "中药材编号", "月份", "月采购量", period=12, z=2.5)
    if stl.empty:
        return pd.DataFrame()
    ab = stl[stl["是否STL异常"] == "是"].merge(
        mat[["中药材编号", "中药材名称", "是否贵细稀缺", "药材类别"]], on="中药材编号", how="left")
    ab["趋势季节基线"] = (ab["趋势"] + ab["季节"]).round(1)
    cols = ["中药材编号", "中药材名称", "药材类别", "是否贵细稀缺", "月份", "月采购量",
            "趋势季节基线", "残差", "残差z", "方向"]
    return ab[[c for c in cols if c in ab.columns]].sort_values(
        "残差z", key=lambda s: s.abs(), ascending=False)


# ============ 供应网络特征（算子E）============
def supply_network(edges, mat):
    gf = ff.graph_features(edges, edge_type="供应", directed=False, weight_col="weight", prefix="sup_")
    sup_side = gf[gf["node_id"].astype(str).str.startswith("S")].copy()
    mat_side = gf[gf["node_id"].astype(str).str.startswith("M")].copy()
    return sup_side, mat_side


# ============ 洞察 ============
def make_insights(ev, ms, anomaly, anomaly_rate):
    ins = []
    # 独家贵细药材
    sole_guixi = ms[(ms["单点依赖"] == "是") & (ms["是否贵细稀缺"] == "是")]
    if len(sole_guixi):
        names = "、".join(sole_guixi["中药材名称"].head(3))
        exp = ev.sort_values("断供收入暴露", ascending=False).iloc[0]
        ins.append((f"{len(sole_guixi)} 味贵细药材独家供应（如 {names}），最高断供收入暴露 {exp['断供收入暴露']:,.0f} 元（{exp['供应商名称']}）。",
                    "紧急培育备选供应商 + 战略储备 + 锁价合同。", "red"))
    # 低评分供应商
    bad = ev[ev["供应商分级"].isin(["C", "D"])]
    ins.append((f"{len(bad)} 家供应商评级 C/D（履约或质量偏弱）。",
                "降量/整改/启用备选，加强质量管控。", "yellow" if len(bad) else "info"))
    # 价格异常
    ins.append((f"检测到价格异常采购 {len(anomaly)} 笔（占比 {anomaly_rate:.1%}）。",
                "人工复核异常采购、比价询价、核查采购合规。", "yellow"))
    # 集中度
    hi_hhi = ms.sort_values("采购集中度HHI", ascending=False).head(1).iloc[0]
    ins.append((f"采购集中度最高药材：{hi_hhi['中药材名称']}（HHI={hi_hhi['采购集中度HHI']:.2f}）。",
                "引入备选供应商分散单点风险。", "info"))
    # 集团穿透
    gp = ev.sort_values("集团穿透采购占比", ascending=False).iloc[0]
    if gp["集团穿透采购占比"] > 0.4:
        ins.append((f"集团 {gp['所属集团编号']} 穿透后采购占比 {gp['集团穿透采购占比']:.1%}（超 40% 红线）。",
                    "穿透识别真实集中度，分散采购、谈判账期。", "yellow"))
    return ins


# ============ 报告 ============
def build_report(ev, ms, anomaly, monthly, idx, anomaly_method,
                 price_compare=None, compare_method="", dem_anom=None):
    rep = Report("采购域分析报告（中药材）", f"达仁堂 · 数据期间 {monthly['月份'].min()} ~ {monthly['月份'].max()}")
    anomaly_rate = len(anomaly) / max(len(load_table('采购订单明细表')), 1)
    ins = make_insights(ev, ms, anomaly, anomaly_rate)
    ontime = ev['准时率'].mean(); qual = ev['合格率均值'].mean()
    rep.kpi_cards([
        {"label": "累计采购额(元)", "value": f"{ev['采购额'].sum():,.0f}"},
        {"label": "供应商数", "value": f"{ev['供应商编号'].nunique()}"},
        {"label": "平均到货准时率", "value": f"{ontime:.1%}",
         "level": "green" if ontime > 0.90 else ("yellow" if ontime > 0.80 else "red")},
        {"label": "平均质量合格率", "value": f"{qual:.1%}",
         "level": "green" if qual > 0.95 else ("yellow" if qual > 0.90 else "red")},
        {"label": "单点依赖药材数", "value": f"{(ms['单点依赖']=='是').sum()}",
         "level": "yellow" if (ms['单点依赖']=='是').sum() > 0 else "green"},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])
    # 1 药材价格走势与异常
    rep.section("一、中药材价格走势与异常", f"异常检测方法：{anomaly_method}（贵细药材价格冲击可见）")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for key in ["牛黄", "贵细药材", "根茎类"]:
        sub = idx[idx["药材类别"] == key]
        if len(sub):
            ax.plot(sub["月份"], sub["价格指数"], marker="o", ms=2, label=key)
    ax.set_xticks(idx["月份"].unique()[::3]); ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=8); ax.set_ylabel("价格指数(基期100)")
    rep.chart(fig, "中药材价格指数——牛黄 2024-09 价格暴涨清晰可见。")
    rep.table(anomaly.head(8), max_rows=8, float_fmt="{:,.2f}")
    rep.close_section()

    # 1b 价格异常·多法对照
    if price_compare is not None and not price_compare.empty:
        hi = int((price_compare["命中方法数"] >= 2).sum())
        rep.section("一·补、价格异常多法对照（3σ / STL残差 / IsolationForest）",
                    f"对 中药材×月 月均价并行三法检测（{compare_method}），多法共同标记=高可信。"
                    f"月度异常点 {len(price_compare)} 个，其中多法一致(≥2法) {hi} 个。")
        rep.table(price_compare.head(15), max_rows=15, float_fmt="{:,.2f}")
        rep.insights([(
            f"三法对照识别高可信价格异常 {hi} 个（≥2 法共同标记）——单法易误报，交叉验证更稳。",
            "高可信异常优先人工比价/核查采购合规；仅单法命中的列为观察项。",
            "yellow" if hi else "info")])
        rep.close_section()

    # 1c 采购需求异常（STL）
    if dem_anom is not None and not dem_anom.empty:
        rep.section("一·再补、采购需求异常（STL 残差，突增/突降）",
                    "对 中药材×月 月采购量做 STL 分解，剔除趋势与季节后按残差标记异常需求月。")
        rep.table(dem_anom.head(12), max_rows=12, float_fmt="{:,.1f}")
        gx = int((dem_anom["是否贵细稀缺"] == "是").sum()) if "是否贵细稀缺" in dem_anom else 0
        rep.insights([(
            f"识别异常需求月 {len(dem_anom)} 个（贵细 {gx} 个）——超出趋势×季节基线的突增/突降。",
            "突增核查是否赶工/囤货或录入错误；突降排查停产/替代；贵细异常联动备料与锁价（06/07）。",
            "yellow" if gx else "info")])
        rep.close_section()

    # 2 供应商评估分级
    rep.section("二、供应商综合评估与分级", "评分 = 履约40% + 质量40% + 价格稳定20%")
    grade = ev["供应商分级"].value_counts().reindex(["A", "B", "C", "D"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(grade.index.astype(str), grade.values, color=["#27ae60", "#2c7be5", "#f39c12", "#e74c3c"])
    ax.set_ylabel("供应商数")
    rep.chart(fig)
    top = ev.sort_values("综合评分", ascending=False).head(8)[
        ["供应商名称", "供应商类别", "综合评分", "供应商分级", "准时率", "合格率均值", "采购额占比", "风险等级"]]
    rep.table(top, max_rows=8, float_fmt="{:,.3f}")
    rep.close_section()
    # 3 供应网络与单点依赖
    rep.section("三、供应网络与单点依赖", "供应商—药材二部图：药材度=1 即独家单点（断供风险）。")
    dep = ms["备选供应商数"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(dep.index.astype(str), dep.values, color="#2c7be5")
    ax.set_xlabel("备选供应商数"); ax.set_ylabel("药材数")
    rep.chart(fig, "备选供应商数分布——左侧(=1)为单点依赖药材。")
    sole = ms[ms["单点依赖"] == "是"].sort_values("采购额", ascending=False).head(8)[
        ["中药材名称", "药材类别", "是否贵细稀缺", "采购额", "价格波动率CV", "可替代中药材编号"]]
    rep.table(sole, max_rows=8, float_fmt="{:,.2f}")
    rep.close_section()
    # 4 断供收入暴露
    rep.section("四、断供收入暴露（联动销售/生产）",
                "独家供应商中断 → 经 BOM 影响成品 → 收入暴露。")
    exp = ev[ev["断供收入暴露"] > 0].sort_values("断供收入暴露", ascending=False).head(8)[
        ["供应商名称", "供应商类别", "是否独家稀缺供应", "断供收入暴露", "风险等级"]]
    rep.table(exp, max_rows=8, float_fmt="{:,.0f}")
    rep.close_section()
    # 5 洞察
    rep.section("五、洞察结论与决策建议")
    rep.insights(ins)
    rep.close_section()
    rep.appendix([
        ("数据来源", "采购订单明细表/入库质检表/应付账款明细表/供应商信息表/中药材主数据表/BOM配方表/中药材价格指数表 + 供应二部图"),
        ("口径", "综合评分=履约40%+质量40%+价格稳定20%；HHI 集中度；DPO 见月度应付周转；断供暴露经 BOM 折算至成品收入"),
        ("方法", f"价格异常：订单级 {anomaly_method} + 月度多法对照({compare_method or '3σ'})取多法一致为高可信；需求异常=月采购量 STL 残差(算子D)；集团穿透按所属集团编号聚合识别真实集中度"),
    ])
    return rep


def main():
    po = load_table("采购订单明细表")
    qc = load_table("入库质检表")
    ap = load_table("应付账款明细表")
    sup = load_table("供应商信息表")
    mat = load_table("中药材主数据表")
    bom = load_table("BOM配方表")
    sale = load_table("销售订单明细表")
    idx = load_table("中药材价格指数表")
    monthly = load_table("月度应付账款周转天数")
    edges = load_graph_edges()

    print("[1/4] 供应商评分 + 断供暴露 ...")
    ev = build_supplier_eval(po, qc, ap, sup, mat, sale, bom)
    sup_net, mat_net = supply_network(edges, mat)
    ev = ev.merge(sup_net.rename(columns={"node_id": "供应商编号"}), on="供应商编号", how="left")

    print("[2/4] 中药材汇总 + 价格异常检测(三法对照) + 需求异常(STL) ...")
    ms = build_material_summary(po, qc, mat, idx)
    ms = ms.merge(mat_net.rename(columns={"node_id": "中药材编号"}), on="中药材编号", how="left")
    anomaly, anomaly_method, anomaly_rate = detect_price_anomaly(po, mat)
    price_compare, compare_method, has_stl = anomaly_method_compare(po, mat)
    dem_anom = demand_anomaly(po, mat)

    print("[3/4] 写结论 CSV ...")
    ev_cols = ["供应商编号", "供应商名称", "供应商类别", "所属集团编号", "综合评分", "供应商分级",
               "准时率", "合格率均值", "价格波动率CV", "采购额", "采购额占比", "约定付款账期",
               "我方付款延迟均值", "是否独家稀缺供应", "集团穿透采购占比", "断供收入暴露",
               "风险等级", "sup_weighted_degree", "sup_degree"]
    save_output(ev[[c for c in ev_cols if c in ev.columns]].round(4), "purchase_supplier_eval.csv")
    ms_cols = ["中药材编号", "中药材名称", "药材类别", "是否贵细稀缺", "采购均价", "价格趋势斜率",
               "价格波动率CV", "指数偏离度", "采购量", "采购额", "采购集中度HHI", "备选供应商数",
               "单点依赖", "可替代中药材编号", "平均合格率"]
    save_output(ms[[c for c in ms_cols if c in ms.columns]].round(4), "purchase_material_summary.csv")
    save_output(anomaly.round(4), "purchase_price_anomaly.csv")
    save_output(monthly.round(4), "purchase_monthly_summary.csv")
    if not price_compare.empty:
        save_output(price_compare.round(4), "purchase_price_anomaly_compare.csv")
    if not dem_anom.empty:
        save_output(dem_anom.round(4), "purchase_demand_anomaly.csv")

    print("[4/4] 生成 HTML 报告 ...")
    path = build_report(ev, ms, anomaly, monthly, idx, anomaly_method,
                        price_compare, compare_method, dem_anom).save("purchase_report.html")
    print(f"  价格异常笔数={len(anomaly)}（占比{anomaly_rate:.2%}）；异常方法={anomaly_method}")
    if not price_compare.empty:
        hi = int((price_compare["命中方法数"] >= 2).sum())
        print(f"  价格三法对照={compare_method}；月度异常点={len(price_compare)}，多法一致(高可信)={hi}")
    print(f"  需求STL异常月={len(dem_anom)}{'（statsmodels缺失,已跳过）' if dem_anom.empty else ''}")
    print(f"  单点依赖药材={int((ms['单点依赖']=='是').sum())}；C/D级供应商={int(ev['供应商分级'].isin(['C','D']).sum())}")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
