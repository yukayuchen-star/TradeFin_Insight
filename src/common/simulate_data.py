# -*- coding: utf-8 -*-
"""TradeFin_Insight 数据仿真主入口（PRD 01）。

用法：  python -m src.common.simulate_data
产出：  data/*.csv（25 表）、data/graph/、data/_eval/主体真值表.csv、data/_validation_report.txt
固定随机种子（42），可复现。
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd

from . import sim_config as C
from .sim_master import build_master
from .sim_transactions import generate
from .sim_graph import build_graph, write_edgelists

# 主数据文件名映射
MASTER_FILES = {
    "客户信息表": "df_customer", "供应商信息表": "df_supplier",
    "中药材主数据表": "df_material", "成品主数据表": "df_product",
    "BOM配方表": "df_bom", "日历表": "df_calendar", "中药材价格指数表": "df_price_index",
}


def _w(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=C.ENCODING)


def validate(m, tx, df_nodes, df_edges) -> str:
    L = []
    def ok(cond):
        return "✅" if cond else "❌"

    df_ar = tx["应收账款明细表"]; df_sale = tx["销售订单明细表"]
    df_fin = tx["财务月度汇总表"]; df_feed = tx["投料明细表"]; df_prod = tx["生产订单表"]

    # 行数
    L.append("=== 表行数 ===")
    counts = {**{k: len(getattr(m, v)) for k, v in MASTER_FILES.items()},
              **{k: len(v) for k, v in tx.items() if isinstance(v, pd.DataFrame)}}
    for k, c in counts.items():
        L.append(f"  {k}: {c}")
    L.append(f"  主体真值表: {len(tx['_truth'])}")
    L.append(f"  图谱 nodes/edges: {len(df_nodes)} / {len(df_edges)}")

    # 坏账率（金额口径）
    L.append("\n=== 信号校验 ===")
    total_ar = float(df_ar["发票金额"].sum())
    bad_amt = float(df_ar[df_ar["坏账标签"] == 1]["剩余应收金额"].sum() +
                    df_ar[df_ar["坏账标签"] == 1]["已回款金额"].sum())
    bad_rate = bad_amt / total_ar if total_ar else 0
    lo, hi = C.BAD_DEBT_RATE_RANGE
    L.append(f"  坏账率(金额)={bad_rate:.3%}  目标[{lo:.0%},{hi:.0%}] {ok(lo<=bad_rate<=hi)}")
    bad_cnt_rate = float((df_ar['坏账标签'] == 1).mean())
    L.append(f"  坏账率(笔数)={bad_cnt_rate:.3%}")

    # Top1 客户集中度（销售额）
    share = df_sale.groupby("客户编号")["销售金额"].sum()
    top1 = float(share.max() / share.sum()) if share.sum() else 0
    lo, hi = C.TOP1_CUSTOMER_SHARE_RANGE
    L.append(f"  Top1客户占比={top1:.2%} 目标[{lo:.0%},{hi:.0%}] {ok(lo<=top1<=hi)}  (巨头={tx['_stats']['tycoon']})")

    # 价格离群比例
    st = tx["_stats"]
    out_rate = st["price_outliers"] / max(st["price_lines"], 1)
    lo, hi = C.PRICE_OUTLIER_RATE_RANGE
    L.append(f"  价格离群比例={out_rate:.2%} 目标[{lo:.0%},{hi:.0%}] {ok(lo<=out_rate<=hi)}")
    L.append(f"  年化增长={st['growth']:.2%}")

    # 到货准时率（PRD §8.2：整体应较高、且随 q_s 上升）
    df_qc = tx["入库质检表"]
    if not df_qc.empty:
        ontime = (df_qc["是否准时"] == "是").mean()
        sup_ot = df_qc.assign(ot=(df_qc["是否准时"] == "是").astype(int)).groupby("供应商编号")["ot"].mean()
        qs = {sid: s["q_s"] for sid, s in m.sup.items()}
        corr = pd.Series(sup_ot).to_frame("ot").assign(qs=lambda d: d.index.map(qs))["ot"].corr(
            pd.Series({k: qs[k] for k in sup_ot.index}))
        L.append(f"  到货准时率(整体)={ontime:.1%}  与q_s相关={corr:.2f}  {ok(ontime>0.6 and corr>0.3)}")

    # 贵细药材价格冲击是否传导（牛黄成品毛利率前后对比）
    guixi_prods = [pid for pid, p in m.prod.items() if p["has_guixi"]]
    if guixi_prods and not df_sale.empty:
        sg = df_sale[df_sale["成品编号"].isin(guixi_prods)].copy()
        pre = sg[sg["月份"] < C.GUIXI_SHOCK_MONTH]["毛利率"].mean()
        post = sg[sg["月份"] >= C.GUIXI_SHOCK_MONTH]["毛利率"].mean()
        L.append(f"  含贵细成品毛利率：冲击前{pre:.3f} → 冲击后{post:.3f}  传导下降{ok(post<pre)}")

    # 物料守恒：投料成本合计 ≈ 生产订单药材投料成本合计
    feed_sum = float(df_feed["投料成本"].sum())
    prod_mat = float(df_prod["药材投料成本"].sum())
    L.append("\n=== 物料/财务守恒 ===")
    L.append(f"  投料成本Σ={feed_sum:,.0f} vs 生产订单药材成本Σ={prod_mat:,.0f}  "
             f"{ok(abs(feed_sum-prod_mat)/max(prod_mat,1)<0.01)}")

    # 汇总=明细：财务月度营收 ≈ 销售明细金额
    rev_fin = float(pd.to_numeric(df_fin["营业收入"]).sum())
    rev_det = float(df_sale["销售金额"].sum())
    L.append(f"  营收：财务月度Σ={rev_fin:,.0f} vs 销售明细Σ={rev_det:,.0f}  "
             f"{ok(abs(rev_fin-rev_det)/max(rev_det,1)<0.005)}")

    # CCC 可复算
    fin2 = df_fin.replace("", np.nan)
    chk = fin2.dropna(subset=["DSO", "DPO", "DIO", "CCC"]).copy()
    if len(chk):
        recompute = pd.to_numeric(chk["DSO"]) + pd.to_numeric(chk["DIO"]) - pd.to_numeric(chk["DPO"])
        diff = (recompute - pd.to_numeric(chk["CCC"])).abs().max()
        L.append(f"  CCC=DSO+DIO-DPO 最大误差={diff:.4f}  {ok(diff<0.01)}")

    # 外键无悬空：图谱边端点都在点表
    node_ids = set(df_nodes["node_id"])
    dangling = (~df_edges["from_id"].isin(node_ids)).sum() + (~df_edges["to_id"].isin(node_ids)).sum()
    L.append("\n=== 图谱 ===")
    L.append(f"  悬空端点数={int(dangling)}  {ok(dangling==0)}")
    L.append("  各 edge_type 边数：")
    for et, c in df_edges["edge_type"].value_counts().items():
        L.append(f"    {et}: {c}")

    # 简易 AUC（若 sklearn 可用）：q_c 对坏账的判别力
    try:
        from sklearn.metrics import roc_auc_score
        y = df_ar["坏账标签"].astype(int).values
        # 用客户 q_c 作为负向分数
        qmap = {cid: c["q_c"] for cid, c in m.cust.items()}
        score = 1 - df_ar["客户编号"].map(qmap).astype(float).values
        if len(set(y)) == 2:
            auc = roc_auc_score(y, score)
            L.append(f"\n  q_c→坏账 AUC={auc:.3f}（参考，真值判别力；建模AUC见05）")
    except Exception as e:
        L.append(f"\n  (跳过AUC: {e})")

    return "\n".join(L)


def main():
    rng = np.random.default_rng(C.SEED)
    print("[1/4] 生成主数据 / 维度 / 隐变量 / 价格指数 ...")
    m = build_master(rng)
    print("[2/4] 生成业务流水（采购→生产→销售→应收/应付）+ 汇总 ...")
    tx = generate(m, rng)
    print("[3/4] 构建图谱点表 / 边表 ...")
    df_nodes, df_edges = build_graph(m, tx)

    print("[4/4] 落盘 + 校验 ...")
    # 主数据
    for fname, attr in MASTER_FILES.items():
        _w(getattr(m, attr), C.DATA_DIR / f"{fname}.csv")
    # 业务表
    for fname, df in tx.items():
        if fname.startswith("_"):
            continue
        _w(df, C.DATA_DIR / f"{fname}.csv")
    # 真值表（独立目录，分析不读）
    _w(tx["_truth"], C.EVAL_DIR / "主体真值表.csv")
    # 图谱
    _w(df_nodes, C.GRAPH_DIR / "graph_nodes.csv")
    _w(df_edges, C.GRAPH_DIR / "graph_edges.csv")
    write_edgelists(df_edges)
    # 校验报告
    report = validate(m, tx, df_nodes, df_edges)
    (C.DATA_DIR / "_validation_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\n完成。数据已写入 {C.DATA_DIR}")


if __name__ == "__main__":
    main()
