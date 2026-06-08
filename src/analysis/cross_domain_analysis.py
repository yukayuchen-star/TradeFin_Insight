# -*- coding: utf-8 -*-
"""跨域联动交叉分析模块（PRD 06 · ★核心创新点）。

把销售/采购/财务/风险四域串成一条经营链路，做单域看不到的交叉洞察：
  1 贵细药材成本传导→毛利侵蚀  2 采购-生产-销售备料覆盖  3 CCC 三域协同
  4 客户价值×信用风险矩阵(+应收回收政策)  5 供应链风险传导→收入暴露(图谱多跳)
  6 应收应付净头寸→现金流 + 供应商应付政策(能晚付不早付) + 营运资金释放总账
  + What-if 情景模拟(牛黄涨价/独家断供/Top1流失)

营运资金闭环：客户应收(回收政策/提速释放) × 供应商应付(延付政策/护栏) → CFO 现金释放清单。
消费 02–05 的结论 CSV 并做交叉，不重复造单域结论。图谱传导基于 graph_edges 基础边多跳拼接。
产出：reports/cross_domain_report.html + outputs/cross_{cost_transmission,material_coverage,
      customer_value_risk,supply_exposure,scenario_sim,ap_policy,working_capital}.csv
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
CAPITAL_COST_RATE = 0.08   # 年化资金成本(中小制造企业融资近似)，用于应收资金占用成本/账期折扣权衡
# —— 政策阈值集中配置(避免散落各函数+报告文案致漂移) ——
EXTEND_DAYS = 15           # 非关键供应商可争取延长账期谈判上限(天)，用于现金释放上限估算
LATE_PAY_DAYS = 7          # 我方付款延迟>此天数 = 显著逾期付(关系/罚息风险)
EROSION_WARN = 0.30        # 风险调整后毛利侵蚀比例≥此 = 明显侵蚀
AR_RELEASE_Q = 0.70        # 应收「提速释放现金」高释放分位(对>0者取)
EXPO_HI_Q = 0.80           # 断供收入暴露 高暴露分位(对>0者取)
ASSUMED_DISCOUNT, DISCOUNT_DAYS = 0.02, 10   # 早付折扣参数化假设(2/10 net)，数据无真实条款


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _pos_quantile_flag(s, q):
    """对>0的值取分位作阈值，标记 >=阈值 的元素。全为0/空→全 False。
    专治零膨胀列(断供暴露/提速释放现金多为0)直接 quantile(q)=0 致 >=0 命中全体的陷阱。"""
    s = _num(s)
    pos = s[s > 0]
    thr = pos.quantile(q) if len(pos) else float("inf")
    return s >= thr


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


# ============ 主题4 深化：客户应收回收政策 + 现金释放 ============
def build_ar_policy(cvr, risk_score, sales_profile):
    """在价值×风险矩阵上叠加「回收效率」维度 → 差异化应收政策 + 提速释放现金。
    全部复用 05 风险结论(回款延迟/回款率/账龄/授信占用) + 02 销售(近12月销售额)，不重算。"""
    rs = risk_score[["客户编号", "平均回款延迟", "回款率", "高账龄逾期占比", "授信占用率"]]
    sp_col = "近12月销售额" if "近12月销售额" in sales_profile.columns else None
    sp = sales_profile[["客户编号"] + ([sp_col] if sp_col else [])].copy()
    if not sp_col:
        sp["近12月销售额"] = 0.0
    m = cvr.merge(rs, on="客户编号", how="left").merge(sp, on="客户编号", how="left")
    for c in ["平均回款延迟", "回款率", "高账龄逾期占比", "授信占用率", "近12月销售额"]:
        m[c] = _num(m[c]).fillna(0)
    # 回收健康分(0~1,越高越健康)：回款率↑好、回款延迟↓好、高账龄↓好（分位秩抗异常值）
    delay_r = m["平均回款延迟"].rank(pct=True)
    aged_r = m["高账龄逾期占比"].rank(pct=True)
    rec_r = m["回款率"].clip(0, 1).rank(pct=True)
    m["回收健康分"] = (0.4 * rec_r + 0.35 * (1 - delay_r) + 0.25 * (1 - aged_r)).round(3)
    # 提速释放现金：消除超期天数 → 释放 N 天销售额（降 DSO N 天的标准口径）
    m["日均销售额"] = (m["近12月销售额"] / 365).round(2)
    m["提速释放现金"] = (m["日均销售额"] * m["平均回款延迟"].clip(lower=0)).round(0)
    # 应收政策：风险(坏账概率 hi/lo) × 回收效率(健康分 hi/lo) 定差异化政策
    risk_hi = m["坏账概率"] >= m["坏账概率"].median()
    rec_lo = m["回收健康分"] < m["回收健康分"].median()
    m["应收政策"] = np.select(
        [~risk_hi & ~rec_lo, ~risk_hi & rec_lo, risk_hi & ~rec_lo, risk_hi & rec_lo],
        ["维持账期·可设早付现金折扣换更快回款",
         "标准账期+自动催缴·缩短宽限期",
         "控敞口·逐步降授信(回款尚可暂留)",
         "预付/现结/要担保·停赊销·专人催收"],
        default="标准账期")
    # 催收优先级：P1=释放大(Top30%)×高风险×回收差(真正优先);P2=释放大 或 (高风险×回收差);P3=其余
    # 释放大=对「有超期占用者」取高分位(_pos_quantile_flag 防零膨胀致全体命中)
    rel_hi = _pos_quantile_flag(m["提速释放现金"], AR_RELEASE_Q)
    m["催收优先级"] = np.where(rel_hi & risk_hi & rec_lo, "P1",
                          np.where(rel_hi | (risk_hi & rec_lo), "P2", "P3"))
    return m.sort_values("提速释放现金", ascending=False)


# ============ 主题4 深化②：客户风险调整后毛利（账面繁荣 vs 真实贡献）============
def build_risk_adjusted_margin(cvr, sales_profile, capital_cost_rate=CAPITAL_COST_RATE):
    """在 cvr 上新增风险调整毛利列（不改行数、不重排序——下游 scenario 取 Top1 依赖原序）。
    口径周期一致(年化)、避免除零：账面毛利扣除预期坏账损失 + 应收资金占用成本 = 真实经济贡献。"""
    out = cvr.copy()
    sp = sales_profile[["客户编号"]].copy()
    sp["毛利率"] = _num(sales_profile.get("毛利率")).clip(0, 1)
    out = out.merge(sp, on="客户编号", how="left")
    out["毛利率"] = out["毛利率"].fillna(0.0)
    if "近12月销售额" not in out.columns:
        rev = sales_profile[["客户编号"]].copy()
        rev["近12月销售额"] = _num(sales_profile.get("近12月销售额"))
        out = out.merge(rev, on="客户编号", how="left")
    rev12 = _num(out["近12月销售额"]); ar = _num(out.get("剩余应收")); bad = _num(out.get("坏账概率"))
    out["年化毛利"] = (rev12 * out["毛利率"]).round(0)
    out["预期坏账损失"] = (bad * ar).round(0)
    out["应收资金占用成本"] = (ar * float(capital_cost_rate)).round(0)
    out["风险调整年贡献"] = (out["年化毛利"] - out["预期坏账损失"] - out["应收资金占用成本"]).round(0)
    out["风险调整毛利率"] = np.where(rev12 > 0, (out["风险调整年贡献"] / rev12.where(rev12 > 0)).round(4), np.nan)
    out["毛利侵蚀比例"] = np.where(out["年化毛利"] > 0,
                                ((out["年化毛利"] - out["风险调整年贡献"]) / out["年化毛利"].where(out["年化毛利"] > 0)).round(4),
                                np.nan)
    er = out["毛利侵蚀比例"]
    out["账面真实性"] = np.select(
        [(out["年化毛利"] > 0) & (out["风险调整年贡献"] <= 0), er >= EROSION_WARN],
        ["账面高估(警示)", "明显侵蚀"], default="稳健")
    return out


# ============ 主题4 深化③：客户类型 × 功能类别 毛利-回款交叉矩阵（销售政策指引）============
def build_segment_category_matrix(sale, ar):
    """逐 (客户类型 × 功能类别) 交叉 销售毛利(sale) × 回款速度(ar)，定四象限销售政策。"""
    keys = ["客户类型", "功能类别"]
    g = sale.groupby(keys, dropna=False).agg(
        销售额=("销售金额", "sum"), 毛利额=("毛利", "sum"), 订单行数=("销售金额", "size")).reset_index()
    g["毛利率"] = (g["毛利额"] / g["销售额"].where(g["销售额"] > 0, np.nan)).round(4)
    a = ar.rename(columns={"成品功能类别": "功能类别"}).copy()
    a["_逾期"] = (a["是否逾期"].astype(str) == "是").astype(int)
    r = a.groupby(keys, dropna=False).agg(
        平均逾期天数=("逾期天数", "mean"), 逾期率=("_逾期", "mean"),
        发票金额合计=("发票金额", "sum"), 已回款合计=("已回款金额", "sum")).reset_index()
    r["回款率"] = (r["已回款合计"] / r["发票金额合计"].where(r["发票金额合计"] > 0, np.nan)).round(4)
    m = g.merge(r, on=keys, how="outer")
    # 阈值用「组合整体」基准(销量/发票加权)而非各格无权重中位数——否则小众格会左右大格的高低判定。
    gm_ref = _num(sale["毛利"]).sum() / max(_num(sale["销售金额"]).sum(), 1e-9)   # 组合整体毛利率
    od_ref = _num(ar["逾期天数"]).mean()                                          # 组合整体平均逾期天数(发票级)
    hi_gm = (m["毛利率"] >= gm_ref); fast = (m["平均逾期天数"] <= od_ref)
    m["综合评级"] = np.select(
        [m["毛利率"].isna() | m["平均逾期天数"].isna(),
         hi_gm & fast, hi_gm & ~fast, ~hi_gm & fast],
        ["数据不足", "黄金(主推)", "提毛利留意回款", "走量/控成本"], default="规避/严控账期")
    m["现金质量毛利"] = (m["毛利额"] * m["回款率"].fillna(m["回款率"].median(skipna=True))).round(0)
    return m.sort_values("现金质量毛利", ascending=False, na_position="last").reset_index(drop=True)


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


# ============ 新增主题：供应商应付政策（能晚付不早付，受断供风险护栏）============
def build_ap_policy(supplier_eval, period_months=12):
    """采购×财务×风险交叉：诊断付款时机(早付/逾期付)，评估可延付空间(独家/高断供为护栏)，
    量化「晚付不早付」可释放现金。复用 03 供应商评估结论，不重算。"""
    s = supplier_eval.copy()
    if s.empty:
        return s
    for c in ["约定付款账期", "我方付款延迟均值", "采购额", "采购额占比", "断供收入暴露"]:
        if c in s:
            s[c] = _num(s[c]).fillna(0)
    s["实际付款周期"] = (s["约定付款账期"] + s["我方付款延迟均值"]).round(1)
    s["账期利用率"] = (s["实际付款周期"] / s["约定付款账期"].replace(0, np.nan)).round(3)
    # 采购额为全期(period_months)累计 → 先年化再 /365，否则日均应付会按倍数高估(36月数据会高估3x)
    年数 = max(period_months / 12, 1e-9)
    日均应付 = s["采购额"] / (年数 * 365)
    d = s["我方付款延迟均值"]
    # 付款时机：付款延迟天数 = 实际付款−到期日（>0=逾期付，<0=提前付）
    s["付款时机"] = np.select([d < 0, d > LATE_PAY_DAYS], ["提前付(现金机会损失)", "显著逾期付(关系/罚息风险)"],
                             default="按期付(轻微延迟)")
    # 护栏：独家 / 高断供暴露 / 风险等级高 → 保关系优先付，勿为省息拖延
    sole = s["是否独家稀缺供应"].astype(str).eq("是") if "是否独家稀缺供应" in s else pd.Series(False, index=s.index)
    # 断供暴露多为 0(仅单点供应商>0)，对「有暴露者」取高分位(防 q=0 命中全体)
    expo_hi = _pos_quantile_flag(s["断供收入暴露"], EXPO_HI_Q) if "断供收入暴露" in s else pd.Series(False, index=s.index)
    risk_hi = s["风险等级"].astype(str).str.contains("高") if "风险等级" in s else pd.Series(False, index=s.index)
    must_pay = sole | expo_hi | risk_hi
    s["关键供应商"] = np.where(must_pay, "是", "否")
    s["可延付空间"] = np.where(must_pay, "低(保关系/断供风险)",
                          np.where(d < 0, "高(正被早付)", "中-高(可谈判延长)"))
    # 释放现金：① 停早付用满账期（本数据多为逾期付，故多为0）② 非关键争取延长账期(上限估算)
    s["停早付释放现金"] = np.where(~must_pay, (-d).clip(lower=0) * 日均应付, 0).round(0)
    s["争取延长释放现金"] = np.where(~must_pay, EXTEND_DAYS * 日均应付, 0).round(0)
    s["应付政策"] = np.select(
        [must_pay & (d > LATE_PAY_DAYS),
         must_pay,
         (~must_pay) & (d < 0),
         ~must_pay],
        ["⚠️纠正逾期·按期付保关系（独家/高断供，断供>省息）",
         "保关系按期付·勿进一步拖延",
         "停止早付·用满约定账期释放现金",
         "非关键·正式争取延长账期（把拖欠转约定，释放现金且避罚息；若对方提供早付折扣见§6·补2权衡）"],
        default="维持")
    return s.sort_values(["关键供应商", "争取延长释放现金"], ascending=[True, False])


# ============ 营运资金释放总账（AR 提速 + AP 延付，CFO 现金释放清单）============
def build_working_capital_release(ar, ap, fin):
    """合并 客户应收提速 + 供应商应付延付 的可释放现金，量化对 CCC 的改善天数。"""
    ar_rel = float(ar.loc[ar["催收优先级"].isin(["P1", "P2"]), "提速释放现金"].sum()) if not ar.empty else 0.0
    ap_early = float(ap["停早付释放现金"].sum()) if not ap.empty else 0.0
    ap_extend = float(ap["争取延长释放现金"].sum()) if not ap.empty else 0.0
    rows = [
        {"释放渠道": "应收提速（催收 P1/P2 客户回到约定账期）", "可释放现金": round(ar_rel, 0),
         "杠杆": "降 DSO", "约束": "客户接受度/催收力度"},
        {"释放渠道": "应付停早付（用满约定账期）", "可释放现金": round(ap_early, 0),
         "杠杆": "升 DPO", "约束": "本期多为逾期付，空间有限"},
        {"释放渠道": f"应付争取延长账期（+{EXTEND_DAYS}天·非关键·需谈判）", "可释放现金": round(ap_extend, 0),
         "杠杆": "升 DPO", "约束": "上限估算，受供应商接受度约束；独家/高断供已排除"},
    ]
    df = pd.DataFrame(rows)
    total = float(df["可释放现金"].sum())
    日均营收 = (_num(fin["营业收入"]).mean() / 30) if (not fin.empty and "营业收入" in fin) else 0.0
    ccc_days = round(total / 日均营收, 1) if 日均营收 > 0 else float("nan")
    return df, total, ccc_days


# ============ 应付政策深化：账期 × 早付折扣 权衡（折扣为参数化假设）============
def build_term_discount_tradeoff(ap, capital_cost_rate=CAPITAL_COST_RATE, assumed_discount=ASSUMED_DISCOUNT,
                                 discount_days=DISCOUNT_DAYS, period_months=12):
    """逐供应商比较「取早付折扣」vs「用满/延长账期」。数据无真实折扣条款，故折扣为参数化假设(默认 2/10 net)。
    这是对 build_ap_policy 延付政策的**条件化细化**：若供应商提供早付折扣且其隐含年化成本>我方资金成本，
    则取折扣早付优于延付；无折扣才回到延付政策。关键供应商受护栏=保关系优先付，不参与纯财务择优。"""
    if ap.empty:
        return ap
    df = ap.copy()
    d = float(assumed_discount)
    年数 = max(period_months / 12, 1e-9)
    term = _num(df.get("约定付款账期")); 采购额年化 = _num(df.get("采购额")) / 年数   # 采购额为全期累计→年化
    eff = (term - discount_days).clip(lower=1).where((term.notna()) & (term > 0))   # 有效付款窗口
    forgo = (d / (1.0 - d)) if d < 1.0 else np.nan
    放弃折扣年化成本 = (forgo * 365.0 / eff)
    财务划算 = 放弃折扣年化成本 > capital_cost_rate
    建议 = pd.Series(np.where(放弃折扣年化成本.isna(), "账期缺失·无法测算",
                            np.where(财务划算, "若供应商提供折扣→取折扣早付(优于延付)", "无折扣优势→维持延付政策(用满/延长账期)")),
                   index=df.index, dtype=object)
    key = df.get("关键供应商").astype(str).str.strip().eq("是") if "关键供应商" in df else pd.Series(False, index=df.index)
    建议 = 建议.mask(key, "保关系优先付(独家/高断供,断供>省息)")
    out = df[["供应商编号", "供应商名称", "约定付款账期", "采购额", "关键供应商"]].copy()
    out["假设折扣率"] = d
    out["资金成本率(参数)"] = float(capital_cost_rate)
    out["放弃折扣年化成本"] = 放弃折扣年化成本.round(4)
    out["取折扣早付年化净收益率"] = (放弃折扣年化成本 - capital_cost_rate).round(4)
    out["取折扣年节省现金(假设)"] = (d * 采购额年化).round(0)
    out["建议"] = 建议
    return out.sort_values("取折扣早付年化净收益率", ascending=False, na_position="last")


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
        t1 = cvr.loc[cvr["累计毛利"].idxmax()]   # 显式取毛利最大客户(不依赖 cvr 传入排序)
        rev1 = sale[sale["客户编号"] == t1["客户编号"]]["销售金额"].sum()
        gp1 = t1["累计毛利"]
        rows.append({"情景": f"Top1客户流失({t1['客户名称']})", "冲击参数": "客户流失100%",
                     "影响范围": "单一最大客户", "毛利影响": round(-gp1, 2), "毛利率影响pct": 0.0,
                     "收入影响": round(-rev1, 2), "收入暴露": round(rev1, 2),
                     "CCC影响天": -3.0, "敏感度": round(rev1 / total_rev, 4),
                     "建议": "中长尾客户分散依赖/关键客户保级"})
    return pd.DataFrame(rows)


# ============ 洞察 ============
def make_insights(ct, cov, cvr, expo, syn, scen, ap=None, wc=None, wc_total=0, wc_ccc=float("nan"),
                  segcat=None, tradeoff=None):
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
    # 应收回收政策（主题4 深化）
    if "提速释放现金" in cvr.columns:
        p1 = cvr[cvr["催收优先级"] == "P1"]
        ins.append((f"应收提速：P1 优先催收客户 {len(p1)} 家，全量客户回款回到约定账期可释放现金约 "
                    f"{cvr['提速释放现金'].sum():,.0f} 元。",
                    "P1（高释放×高风险/差回收）专人催收+收紧账期/要担保；优质客户用早付折扣换更快回款（联动 05）。",
                    "yellow" if len(p1) else "info"))
    # 应付政策（能晚付不早付）
    if ap is not None and not ap.empty:
        n_key = int((ap["关键供应商"] == "是").sum())
        late_key = ap[(ap["关键供应商"] == "是") & (ap["我方付款延迟均值"] > LATE_PAY_DAYS)]
        ins.append((f"应付「能晚付不早付」：{n_key} 家关键供应商(独家/高断供)应保关系优先付"
                    f"{'，其中 ' + str(len(late_key)) + ' 家当前显著逾期付需纠正' if len(late_key) else ''}；"
                    f"非关键供应商正式争取延长账期可释放现金约 {ap['争取延长释放现金'].sum():,.0f} 元。",
                    "独家/高断供供应商断供>省息、按期付；非关键把非正式拖欠转为约定长账期，合法占用且避罚息（联动 03/04）。",
                    "yellow" if len(late_key) else "info"))
    # 营运资金释放总账
    if wc is not None and not wc.empty:
        ins.append((f"营运资金释放总账：AR 提速 + AP 延付合计可释放现金约 {wc_total:,.0f} 元，"
                    f"约相当于 CCC 改善 {wc_ccc} 天。",
                    "按渠道排序落地：优先低摩擦项（停早付/优质客户折扣），延长账期项需采购谈判推进（CFO 决策）。",
                    "info"))
    # 风险调整毛利
    if "账面真实性" in cvr.columns:
        worst = cvr.dropna(subset=["毛利侵蚀比例"]).sort_values("毛利侵蚀比例", ascending=False).head(1)
        n_bad = int((cvr["账面真实性"] != "稳健").sum())
        msg = (f"风险调整后毛利：扣预期坏账+应收资金占用后，{n_bad} 家客户账面毛利被明显高估"
               + (f"（最高侵蚀 {worst.iloc[0]['毛利侵蚀比例']:.0%}，{worst.iloc[0]['客户名称']}）" if len(worst) else "") + "。")
        ins.append((msg, "对侵蚀大客户按真实贡献重排资源：收紧账期/要担保，勿被账面高毛利误导（联动 04/05）。",
                    "yellow" if n_bad else "info"))
    # 销售毛利-回款矩阵
    if segcat is not None and not segcat.empty:
        gold = segcat[segcat["综合评级"] == "黄金(主推)"]
        avoid = segcat[segcat["综合评级"] == "规避/严控账期"]
        ins.append((f"销售政策矩阵：{len(gold)} 个(客户类型×品类)组合属「黄金(高毛利+快回款)」、"
                    f"{len(avoid)} 个属「规避/严控账期(低毛利+慢回款)」。",
                    "资源向黄金组合倾斜；规避组合收紧信用期或退出，避免现金被低质量毛利占用（联动 02/05）。",
                    "info"))
    # 账期×折扣权衡
    if tradeoff is not None and not tradeoff.empty:
        take = int(tradeoff["建议"].str.contains("取折扣").sum())
        ins.append((f"账期×折扣权衡（延付政策的条件化细化，假设 2/10 net）：默认无折扣时延付最优；"
                    f"但 {take} 家非关键供应商若提供早付折扣，其放弃成本远高于我方资金成本，取折扣早付反优于延付。"
                    f"（对折扣率假设高度敏感，须以真实条款重算）",
                    "向这些供应商争取早付折扣并以真实条款测算择优；无折扣则维持延付；关键供应商仍保关系优先付（联动 03/04）。",
                    "info"))
    # 情景
    if not scen.empty:
        s2 = scen[scen["情景"].str.contains("断供")]
        if len(s2):
            ins.append((f"What-if：{s2.iloc[0]['情景']} 将冲击收入约 {abs(s2.iloc[0]['收入影响']):,.0f} 元。",
                        "据敏感度排序优先处置高暴露链路。", "info"))
    return ins


# ============ 报告 ============
def build_report(ct, cov, cvr, expo, syn, scen, fin, ap=None, wc=None, wc_total=0, wc_ccc=float("nan"),
                 segcat=None, tradeoff=None):
    rep = Report("跨域联动交叉分析报告", f"达仁堂 · 销售×采购×财务×风险 · 至 {C.T0}")
    nh = ct[ct["含牛黄"]]
    ins = make_insights(ct, cov, cvr, expo, syn, scen, ap, wc, wc_total, wc_ccc, segcat, tradeoff)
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

    # 3b 客户应收回收政策（主题4 深化）
    if "提速释放现金" in cvr.columns:
        rep.section("三·补、客户应收回收政策与现金释放",
                    "在价值×风险上叠加「回收效率」(回款率/回款延迟/账龄)，给差异化应收政策；"
                    "提速释放现金=超期天数×日均销售额（回款回到约定账期可释放的占用资金）。")
        pol = cvr.groupby("应收政策").agg(客户数=("客户编号", "count"),
                                         提速释放现金=("提速释放现金", "sum")).reset_index().sort_values("提速释放现金", ascending=False)
        rep.table(pol, float_fmt="{:,.0f}")
        rep.paragraph("提速释放现金 Top（优先催收对象）：")
        top_ar = cvr.sort_values("提速释放现金", ascending=False).head(12)[
            ["客户名称", "客户类型", "累计毛利", "坏账概率", "回收健康分", "平均回款延迟",
             "剩余应收", "提速释放现金", "催收优先级", "应收政策"]]
        rep.table(top_ar, max_rows=12, float_fmt="{:,.2f}")
        rep.close_section()

    # 3c 客户风险调整后毛利（账面繁荣 vs 真实贡献）
    if "风险调整年贡献" in cvr.columns:
        n_bad = int((cvr["账面真实性"] != "稳健").sum())
        rep.section("三·再补、客户风险调整后毛利（账面繁荣 vs 真实贡献）",
                    f"年化毛利扣除「预期坏账损失(坏账概率×剩余应收)」与「应收资金占用成本(剩余应收×{CAPITAL_COST_RATE:.0%})」"
                    f"= 真实经济贡献；{n_bad} 家客户账面毛利被明显高估。")
        top_er = cvr.dropna(subset=["毛利侵蚀比例"]).sort_values("毛利侵蚀比例", ascending=False).head(12)[
            ["客户名称", "客户类型", "年化毛利", "预期坏账损失", "应收资金占用成本",
             "风险调整年贡献", "风险调整毛利率", "毛利侵蚀比例", "账面真实性"]]
        rep.table(top_er, max_rows=12, float_fmt="{:,.2f}")
        rep.close_section()

    # 3d 客户类型×品类 毛利-回款交叉矩阵（销售政策指引）
    if segcat is not None and not segcat.empty:
        rep.section("三·三补、客户类型 × 功能类别 毛利-回款矩阵（销售政策四象限）",
                    "交叉销售毛利率(02)与回款速度(应收逾期天数)：黄金=高毛利+快回款(主推)，规避=低毛利+慢回款(严控账期)。")
        try:
            piv = segcat.pivot_table(index="客户类型", columns="功能类别", values="毛利率", aggfunc="mean")
            fig, ax = plt.subplots(figsize=(7.5, 3.2))
            im = ax.imshow(piv.values, cmap="YlGn", aspect="auto")
            ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, fontsize=7, rotation=30, ha="right")
            ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=7)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    v = piv.values[i, j]
                    if v == v:
                        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6)
            fig.colorbar(im, ax=ax, fraction=0.025); ax.set_title("毛利率热力(客户类型×功能类别)", fontsize=8)
            rep.chart(fig, "底色=毛利率；结合下表评级看回款速度。")
        except Exception:
            pass
        show_sc = segcat.head(14)[["客户类型", "功能类别", "销售额", "毛利率", "平均逾期天数",
                                   "回款率", "现金质量毛利", "综合评级"]]
        rep.table(show_sc, max_rows=14, float_fmt="{:,.2f}")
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

    # 6b 供应商应付政策（能晚付不早付）
    if ap is not None and not ap.empty:
        n_key = int((ap["关键供应商"] == "是").sum())
        rep.section("六·补、供应商应付政策（能晚付不早付）",
                    f"目标：在不伤关系/不冒断供风险的前提下最大化现金占用。诊断付款时机(早付/逾期付)、"
                    f"评估可延付空间；{n_key} 家关键供应商(独家/高断供)设护栏=保关系优先付(断供>省息)。")
        fig, ax = plt.subplots(figsize=(7, 3))
        tm = ap["付款时机"].value_counts()
        ax.bar(tm.index.astype(str), tm.values, color=["#e74c3c", "#f39c12", "#27ae60"][:len(tm)])
        ax.set_ylabel("供应商数"); ax.tick_params(axis="x", labelsize=8)
        rep.chart(fig, "付款时机分布——本期普遍轻微逾期付（现金红利已部分捕获），重点转向"
                       "「非关键正式延长账期 + 关键纠正逾期保关系」。")
        show_ap = ap.head(12)[["供应商名称", "供应商类别", "采购额", "约定付款账期", "我方付款延迟均值",
                               "实际付款周期", "关键供应商", "付款时机", "争取延长释放现金", "应付政策"]]
        rep.table(show_ap, max_rows=12, float_fmt="{:,.1f}")
        rep.close_section()

    # 6b2 账期 × 早付折扣 权衡
    if tradeoff is not None and not tradeoff.empty:
        take = int(tradeoff["建议"].str.contains("取折扣").sum())
        rep.section("六·补2、供应商账期 × 早付折扣权衡（折扣为 2/10 net 参数化假设）",
                    f"本节是 §6·补 延付政策的**条件化细化**，二者不矛盾：默认无折扣时延付(用满/延长账期)最优；"
                    f"但**若供应商提供早付折扣**且其放弃成本(隐含年化) > 我方资金成本 {CAPITAL_COST_RATE:.0%}，则取折扣早付反而更优、应覆盖延付。"
                    f"当前假设 2/10 net 下 {take} 家非关键供应商属此情形；对折扣率假设高度敏感，须以真实条款重算。")
        show_td = tradeoff.head(12)[["供应商名称", "约定付款账期", "放弃折扣年化成本",
                                     "取折扣早付年化净收益率", "取折扣年节省现金(假设)", "关键供应商", "建议"]]
        rep.table(show_td, max_rows=12, float_fmt="{:,.4f}")
        rep.close_section()

    # 6c 营运资金释放总账（AR 提速 + AP 延付）
    if wc is not None and not wc.empty:
        rep.section("六·再补、营运资金释放总账（CFO 现金释放清单）",
                    f"合并应收提速与应付延付的可释放现金：合计约 {wc_total:,.0f} 元 ≈ CCC 改善 {wc_ccc} 天。")
        rep.table(wc, float_fmt="{:,.0f}")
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
        ("应收政策口径", "回收健康分=0.4回款率+0.35(1−回款延迟秩)+0.25(1−高账龄秩)；提速释放现金=超期天数×日均销售额(降DSO标准口径)；政策按 风险(坏账概率,前瞻违约) × 回收(当前催收效率) 两维定——两轴中等负相关(r≈−0.49,非共线)，约1/3客户两轴分歧，故矩阵确在用两个维度而非重复一个"),
        ("应付政策口径", "实际付款周期=约定账期+我方付款延迟均值；「能晚付不早付」=非关键供应商争取延长账期(释放现金=延长天数×日均应付)，独家/高断供(Top20%)/高风险设护栏=保关系优先付，断供>省息"),
        ("风险调整毛利口径", f"年化毛利(近12月销售额×毛利率)−预期坏账损失(坏账概率×剩余应收)−应收资金占用成本(剩余应收×{CAPITAL_COST_RATE:.0%}年化)=真实经济贡献；销售矩阵评级按毛利率/逾期天数全矩阵中位数二分"),
        ("账期折扣口径", "放弃折扣年化成本=折扣率/(1−折扣率)×365/(账期−折扣期)，>资金成本则取折扣早付；折扣为 2/10 net 参数化假设(数据无真实条款)，关键供应商护栏保关系优先付"),
    ])
    return rep


def main():
    feed = load_table("投料明细表")
    prod_order = load_table("生产订单表")
    price_index = load_table("中药材价格指数表")
    sale = load_table("销售订单明细表")
    collect = load_table("历史回款记录表")
    ar = load_table("应收账款明细表")
    inv = load_table("库存月度表")
    matmaster = load_table("中药材主数据表")
    prodmaster = load_table("成品主数据表")
    edges = load_graph_edges()
    fin = load_output("finance_monthly_summary")
    sales_profile = load_output("sales_customer_profile")
    risk_score = load_output("risk_customer_score")
    risk_supplier = load_output("risk_supplier_score")
    supplier_eval = load_output("purchase_supplier_eval")

    print("[1/4] 成本传导 + 备料覆盖 ...")
    ct = build_cost_transmission(feed, prod_order, price_index, sale)
    cov = build_material_coverage(feed, inv, matmaster)

    print("[2/4] 客户价值×风险(+应收政策/风险调整毛利) + 供应商应付政策(+账期折扣) + 销售毛利-回款矩阵 ...")
    cvr = build_customer_value_risk(sales_profile, risk_score)
    cvr = build_ar_policy(cvr, risk_score, sales_profile)              # 主题4 深化①：应收回收政策
    cvr = build_risk_adjusted_margin(cvr, sales_profile)              # 主题4 深化②：风险调整后毛利
    segcat = build_segment_category_matrix(sale, ar)                   # 主题4 深化③：客户类型×品类 毛利-回款矩阵
    period_months = int(fin["月份"].nunique()) if (not fin.empty and "月份" in fin) else 12  # 采购额年化口径
    ap = build_ap_policy(supplier_eval, period_months)                 # 新增主题：供应商应付政策
    tradeoff = build_term_discount_tradeoff(ap, period_months=period_months)  # 应付深化：账期×折扣权衡(参数化假设)
    expo = build_supply_exposure(edges, sale, matmaster, prodmaster, risk_supplier)
    syn = build_ccc_synergy(sale, collect, risk_score)
    wc, wc_total, wc_ccc = build_working_capital_release(cvr, ap, fin)   # 营运资金释放总账

    print("[3/4] 情景模拟 + 写结论 CSV ...")
    scen = scenario_simulation(ct, cvr, expo, fin, sale, prodmaster)
    save_output(ct[["成品编号", "成品名称", "月份", "贵细成本占比", "价格指数", "单位药材成本",
                    "毛利率", "毛利侵蚀额", "传导弹性", "含牛黄"]].round(4), "cross_cost_transmission.csv")
    save_output(cov.round(4), "cross_material_coverage.csv")
    save_output(cvr[["客户编号", "客户名称", "客户类型", "累计毛利", "毛利贡献占比", "坏账概率",
                     "风险等级", "象限", "建议策略", "回收健康分", "平均回款延迟", "回款率",
                     "剩余应收", "提速释放现金", "应收政策", "催收优先级",
                     "年化毛利", "预期坏账损失", "应收资金占用成本", "风险调整年贡献",
                     "风险调整毛利率", "毛利侵蚀比例", "账面真实性"]].round(4), "cross_customer_value_risk.csv")
    save_output(expo.round(4), "cross_supply_exposure.csv")
    save_output(scen.round(4), "cross_scenario_sim.csv")
    save_output(segcat.round(4), "cross_segment_category.csv")
    if not ap.empty:
        save_output(ap[["供应商编号", "供应商名称", "供应商类别", "采购额", "采购额占比", "约定付款账期",
                        "我方付款延迟均值", "实际付款周期", "账期利用率", "是否独家稀缺供应",
                        "断供收入暴露", "关键供应商", "付款时机", "可延付空间", "停早付释放现金",
                        "争取延长释放现金", "应付政策"]].round(4), "cross_ap_policy.csv")
        save_output(tradeoff.round(4), "cross_term_discount.csv")
    save_output(wc.round(0), "cross_working_capital.csv")

    print("[4/4] 生成 HTML 报告 ...")
    path = build_report(ct, cov, cvr, expo, syn, scen, fin, ap, wc, wc_total, wc_ccc,
                        segcat, tradeoff).save("cross_domain_report.html")

    # 自检
    nh_prod = ct[ct["含牛黄"]]["成品编号"].nunique()
    print(f"  含牛黄成品={nh_prod}（应≥1，冲击可传导）"
          f"{'✅' if nh_prod >= 1 else '❌ 数据未含牛黄'}")
    print(f"  备料缺料处={int((cov['备料状态']=='缺料风险').sum())}，"
          f"高价值高风险客户={int((cvr['象限']=='高价值高风险(攻坚)').sum())}，"
          f"供应链暴露源={len(expo)}，情景数={len(scen)}")
    n_p1 = int((cvr['催收优先级'] == 'P1').sum()) if '催收优先级' in cvr else 0
    n_key = int((ap['关键供应商'] == '是').sum()) if not ap.empty else 0
    print(f"  应收: P1催收客户={n_p1}, 提速可释放现金={cvr['提速释放现金'].sum():,.0f}元")
    print(f"  应付: 关键(保关系优先付)供应商={n_key}/{len(ap)}, 争取延长可释放现金={ap['争取延长释放现金'].sum() if not ap.empty else 0:,.0f}元")
    print(f"  营运资金释放总账≈{wc_total:,.0f}元 ≈ CCC 改善 {wc_ccc} 天")
    n_overstate = int((cvr['账面真实性'] != '稳健').sum()) if '账面真实性' in cvr else 0
    print(f"  风险调整毛利: 账面高估/明显侵蚀客户={n_overstate}; 销售矩阵黄金组合={int((segcat['综合评级']=='黄金(主推)').sum())}/{len(segcat)}")
    if not tradeoff.empty:
        print(f"  账期折扣权衡(假设2/10): 取折扣早付划算={int(tradeoff['建议'].str.contains('取折扣').sum())}家")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
