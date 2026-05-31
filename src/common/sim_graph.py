# -*- coding: utf-8 -*-
"""图谱点表/边表生成（PRD 01 §2.2）。MVP 只落基础边；多跳传导/质量追溯在分析层拼接。"""
from __future__ import annotations
import json
import pandas as pd
from collections import defaultdict
from itertools import combinations

from . import sim_config as C
from .sim_master import Master

EDGE_COLS = ["from_id", "to_id", "edge_type", "directed", "weight",
             "金额", "数量", "频次", "占比", "月份", "起始日期", "结束日期", "来源表"]


def _aj(d):
    return json.dumps(d, ensure_ascii=False)


def build_graph(m: Master, tx: dict):
    nodes, edges = [], []

    # ---- 节点 ----
    for cid, c in m.cust.items():
        nodes.append({"node_id": cid, "node_type": "客户", "node_name": c["客户名称"],
                      "attr_json": _aj({"客户类型": c["客户类型"], "信用等级": c["信用等级"],
                                        "销售渠道": c["销售渠道"], "医院等级": c["医院等级"],
                                        "所属集团编号": c["所属集团编号"]})})
    for pid, p in m.prod.items():
        nodes.append({"node_id": pid, "node_type": "成品", "node_name": p["成品名称"],
                      "attr_json": _aj({"功能类别": p["func"], "剂型": p["剂型"],
                                        "含贵细药材": p["含贵细药材"]})})
    for sid, s in m.sup.items():
        nodes.append({"node_id": sid, "node_type": "供应商", "node_name": s["供应商名称"],
                      "attr_json": _aj({"供应商类别": s["供应商类别"], "供应商评级": s["供应商评级"],
                                        "是否独家稀缺供应": s["是否独家稀缺供应"],
                                        "所属集团编号": s["所属集团编号"]})})
    for mid, mm in m.mat.items():
        nodes.append({"node_id": mid, "node_type": "中药材", "node_name": mm["中药材名称"],
                      "attr_json": _aj({"药材类别": mm["药材类别"], "是否贵细稀缺": mm["是否贵细稀缺"],
                                        "道地产区": mm["道地产区"]})})
    for emp in m.salespersons:
        nodes.append({"node_id": emp, "node_type": "销售员", "node_name": emp, "attr_json": "{}"})

    def E(f, t, et, directed=0, weight=1.0, src="", **kw):
        row = {c: "" for c in EDGE_COLS}
        row.update({"from_id": f, "to_id": t, "edge_type": et, "directed": directed,
                    "weight": round(float(weight), 4), "来源表": src})
        for k, v in kw.items():
            row[k] = v
        edges.append(row)

    # ---- 购买（客户—成品）T13 ----
    df_sale = tx["销售订单明细表"]
    if not df_sale.empty:
        g = df_sale.groupby(["客户编号", "成品编号"]).agg(
            金额=("销售金额", "sum"), 数量=("数量", "sum"), 频次=("销售订单号", "nunique")).reset_index()
        for _, r in g.iterrows():
            E(r["客户编号"], r["成品编号"], "购买", 0, r["金额"], "T13",
              金额=round(r["金额"], 2), 数量=round(r["数量"], 2), 频次=int(r["频次"]))

    # ---- 供应（供应商—药材）T7 ----
    df_po = tx["采购订单明细表"]
    if not df_po.empty:
        g = df_po.groupby(["供应商编号", "中药材编号"]).agg(
            金额=("采购金额", "sum"), 频次=("采购订单号", "nunique")).reset_index()
        for _, r in g.iterrows():
            E(r["供应商编号"], r["中药材编号"], "供应", 0, r["金额"], "T7",
              金额=round(r["金额"], 2), 频次=int(r["频次"]))

    # ---- 配方含（成品—药材）T5 ----
    for pid, recipe in m.bom.items():
        for (mid, qty) in recipe:
            E(pid, mid, "配方含", 0, qty, "T5", 数量=qty)

    # ---- 可替代（药材—药材）T3 ----
    for mid, mm in m.mat.items():
        alt = mm.get("可替代中药材编号")
        if alt:
            E(mid, alt, "可替代", 0, 1.0, "T3")

    # ---- 同集团（客户）T1 ----
    grp = defaultdict(list)
    for cid, c in m.cust.items():
        if str(c["所属集团编号"]).startswith("CG"):
            grp[c["所属集团编号"]].append(cid)
    for gid, members in grp.items():
        for a, b in combinations(sorted(members), 2):
            E(a, b, "同集团", 0, 1.0, "T1")

    # ---- 分销供货（客户—客户，有向）T1 ----
    for cid, c in m.cust.items():
        up = c.get("上级供货客户编号")
        if up:
            E(up, cid, "分销供货", 1, 1.0, "T1")

    # ---- 同集团（供应商）T2 ----
    sgrp = defaultdict(list)
    for sid, s in m.sup.items():
        if str(s["所属集团编号"]).startswith("SG"):
            sgrp[s["所属集团编号"]].append(sid)
    for gid, members in sgrp.items():
        for a, b in combinations(sorted(members), 2):
            E(a, b, "同集团", 0, 1.0, "T2")

    # ---- 客户归属销售员 T1/T13 ----
    bad_by_cust = df_sale.groupby("客户编号")["销售金额"].sum() if not df_sale.empty else {}
    df_ar = tx["应收账款明细表"]
    badamt = df_ar[df_ar["坏账标签"] == 1].groupby("客户编号")["剩余应收金额"].sum() if not df_ar.empty else {}
    for cid, c in m.cust.items():
        amt = float(bad_by_cust.get(cid, 0.0)) if hasattr(bad_by_cust, "get") else 0.0
        E(cid, c["主责销售负责人"], "客户归属销售员", 0, max(amt, 1.0), "T1/T13",
          金额=round(amt, 2))

    df_nodes = pd.DataFrame(nodes)
    df_edges = pd.DataFrame(edges, columns=EDGE_COLS)
    return df_nodes, df_edges


def write_edgelists(df_edges: pd.DataFrame):
    """每个 edge_type 一份无属性 .txt（nx.read_weighted_edgelist 兼容）。"""
    C.EDGELIST_DIR.mkdir(parents=True, exist_ok=True)
    safe = {"购买": "buy", "供应": "supply", "配方含": "bom", "可替代": "substitute",
            "同集团": "same_group", "分销供货": "distribution", "客户归属销售员": "cust_sales"}
    for et, g in df_edges.groupby("edge_type"):
        fn = C.EDGELIST_DIR / f"{safe.get(et, et)}.txt"
        with open(fn, "w", encoding=C.ENCODING) as f:
            for _, r in g.iterrows():
                f.write(f"{r['from_id']} {r['to_id']} {r['weight']}\n")
