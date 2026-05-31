# -*- coding: utf-8 -*-
"""业务流水与汇总表生成（PRD 01 §5、§6、§7、§8）。

链路：采购中药材 → 入库质检 → 投料生产(按BOM, FIFO成本) → 成品库 →
      销售(按FIFO批次成本算毛利) → 应收 → 回款；应付 → 付款；库存三段；财务月度。
所有金额 round(2)。隐变量 q_c/q_s 驱动行为信号。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from collections import defaultdict, deque

from . import sim_config as C
from .sim_master import Master


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _qtr(mon):  # 'YYYY-MM' -> 'YYYYQn'
    y, m = mon.split("-")
    return f"{y}Q{(int(m) - 1) // 3 + 1}"


def _overdue_bucket(days):
    if days <= 0:
        return "未逾期"
    if days <= 30:
        return "1-30天"
    if days <= 60:
        return "31-60天"
    if days <= 90:
        return "61-90天"
    return "90天以上"


def _provision_rate(days, bad):
    if bad:
        return 0.8
    if days <= 0:
        return 0.0
    if days <= 30:
        return 0.05
    if days <= 60:
        return 0.10
    if days <= 90:
        return 0.30
    return 0.50


def generate(m: Master, rng) -> dict:
    months = m.months
    n = len(months)
    T0 = pd.Timestamp(C.T0)
    mfirst, mlast = m.month_first, m.month_last

    # ---------- 销售需求与客户分配（含集中度信号）----------
    growth = float(rng.uniform(*C.ANNUAL_GROWTH_RANGE))
    seasonal = {
        "心脑血管": {11: 1.35, 12: 1.4, 1: 1.35, 2: 1.1, 6: 0.8, 7: 0.78, 8: 0.8},
        "呼吸": {11: 1.3, 12: 1.35, 1: 1.3, 2: 1.1, 3: 1.2, 4: 1.15},
        "解表祛暑": {6: 1.45, 7: 1.5, 8: 1.4, 1: 0.7, 12: 0.7},
        "清热解毒": {6: 1.15, 7: 1.2, 8: 1.15},
        "补益安神": {1: 1.15, 12: 1.15},
        "外用": {},
    }

    def seas(func, mon):
        mm = int(mon.split("-")[1])
        return seasonal.get(func, {}).get(mm, 1.0)

    # 巨头客户（医药商业公司、大型、年度额最大）→ Top1 集中度
    biz = [(cid, c) for cid, c in m.cust.items() if c["客户类型"] == "医药商业公司"]
    biz.sort(key=lambda kv: kv[1]["年度订单金额"], reverse=True)
    tycoon = biz[0][0] if biz else max(m.cust, key=lambda c: m.cust[c]["年度订单金额"])

    # 各成品承载客户（巨头承载全部）
    carriers = {}
    for pid in m.prod:
        lst = [tycoon]
        for cid, c in m.cust.items():
            if cid == tycoon:
                continue
            p_carry = {"医药商业公司": 0.7, "区域代理": 0.55, "公立医院": 0.45,
                       "民营医院": 0.35, "连锁药店": 0.4}[c["客户类型"]]
            if rng.random() < p_carry:
                lst.append(cid)
        carriers[pid] = lst
    weight = {cid: c["年度订单金额"] for cid, c in m.cust.items()}

    base_qty = {pid: float(rng.uniform(1500, 14000)) for pid in m.prod}

    # demand[pid][t] 单位数；sales_alloc：list of (t, cid, pid, qty)
    demand = {pid: np.zeros(n) for pid in m.prod}
    sales_alloc = []
    for pid, p in m.prod.items():
        for t, mon in enumerate(months):
            D = base_qty[pid] * ((1 + growth) ** (t / 12.0)) * seas(p["func"], mon) * rng.normal(1.0, 0.08)
            D = max(0.0, D)
            demand[pid][t] = D
            cs = carriers[pid]
            # 巨头固定份额（集中度信号）
            share_big = float(np.clip(rng.normal(0.30, 0.02), 0.25, 0.34))
            big_qty = D * share_big
            sales_alloc.append((t, tycoon, pid, big_qty))
            rest = D - big_qty
            others = [x for x in cs if x != tycoon]
            if others and rest > 0:
                K = min(len(others), int(rng.integers(8, 22)))
                w = np.array([weight[x] for x in others], dtype=float)
                pick = rng.choice(len(others), size=K, replace=False, p=w / w.sum())
                picked = [others[i] for i in pick]
                wp = np.array([weight[x] for x in picked], dtype=float)
                frac = rng.dirichlet(wp / wp.sum() * 8 + 0.5)
                for cid, fr in zip(picked, frac):
                    q = rest * fr
                    if q >= 1:
                        sales_alloc.append((t, cid, pid, q))

    # 汇总每成品每月实际需求（= 生产目标）
    prod_demand = {pid: np.zeros(n) for pid in m.prod}
    for (t, cid, pid, q) in sales_alloc:
        prod_demand[pid][t] += q

    # ---------- 生产 + 投料（FIFO 成品库）----------
    inv_fifo = {pid: deque() for pid in m.prod}     # (batch_id, remaining_qty, unit_cost)
    # 期初成品库：0.5 个月需求，按标准成本
    for pid, p in m.prod.items():
        open_qty = prod_demand[pid][0] * 0.5
        if open_qty > 0:
            inv_fifo[pid].append([f"MB-OPEN-{pid}", open_qty, p["std_cost"]])

    prod_rows, feed_rows = [], []
    batch_seq = 0
    fg_in_cost = defaultdict(lambda: np.zeros(n))   # 功能类别 -> 成品入库成本
    raw_usage_cost = defaultdict(lambda: np.zeros(n))   # 药材类别 -> 投料成本（出库）
    raw_usage_qty = defaultdict(lambda: np.zeros(n))    # 中药材编号 -> 投料量
    prod_labor_oh = np.zeros(n)   # 月度 人工+制造费用 现金口径

    for t, mon in enumerate(months):
        for pid, p in m.prod.items():
            plan = prod_demand[pid][t] * 1.02          # 略含损耗缓冲
            if plan <= 0:
                continue
            yield_rate = float(np.clip(rng.normal(0.97, 0.015), 0.9, 0.999))
            actual = plan * yield_rate
            # 投料成本（按 BOM × 当期投料单价）
            mat_cost = 0.0
            feeds = []
            for (mid, qty_per_1000) in m.bom[pid]:
                mm = m.mat[mid]
                feed_qty_plan = qty_per_1000 * (plan / 1000.0)
                feed_qty = qty_per_1000 * (actual / 1000.0) * float(rng.normal(1.01, 0.01))
                unit_price = mm["std_price"] * float(m.mat_price_factor[mid][t])
                cost = feed_qty * unit_price
                mat_cost += cost
                feeds.append((mid, mm, feed_qty_plan, feed_qty, unit_price, cost))
                raw_usage_cost[mm["药材类别"]][t] += cost
                raw_usage_qty[mid][t] += feed_qty
            labor = mat_cost * p["labor_ratio"]
            oh = mat_cost * p["oh_ratio"]
            total_cost = mat_cost + labor + oh
            unit_cost = total_cost / actual if actual else p["std_cost"]
            prod_labor_oh[t] += labor + oh
            fg_in_cost[p["func"]][t] += unit_cost * actual

            batch_seq += 1
            bid = f"MB{batch_seq:06d}"
            start = mfirst[mon] + pd.Timedelta(days=int(rng.integers(0, 12)))
            finish = start + pd.Timedelta(days=int(rng.integers(5, 21)))
            prod_rows.append({
                "生产批次号": bid, "成品编号": pid, "成品名称": p["成品名称"], "剂型": p["剂型"],
                "计划产量": round(plan, 2), "实际产量": round(actual, 2),
                "良品率": round(yield_rate, 4), "损耗率": round(1 - yield_rate, 4),
                "开工日期": start.strftime("%Y-%m-%d"), "完工日期": finish.strftime("%Y-%m-%d"),
                "药材投料成本": round(mat_cost, 2), "人工成本": round(labor, 2),
                "制造费用": round(oh, 2), "单位生产成本": round(unit_cost, 4),
                "成品入库日期": finish.strftime("%Y-%m-%d"), "生产状态": "已入库",
                "月份": mon, "季度": _qtr(mon),
            })
            inv_fifo[pid].append([bid, actual, unit_cost])
            for (mid, mm, fqp, fq, up, cost) in feeds:
                # 简化：投料来源批次取该药材当期主供应商入库批（稍后采购生成入库批号映射，难精确，留空可选）
                feed_rows.append({
                    "生产批次号": bid, "成品编号": pid, "中药材编号": mid,
                    "中药材名称": mm["中药材名称"],
                    "是否贵细稀缺": mm["是否贵细稀缺"],
                    "计划投料量": round(fqp, 4), "实际投料量": round(fq, 4),
                    "投料单价": round(up, 4), "投料成本": round(cost, 2),
                    "来源药材入库批号": "",
                    "投料日期": start.strftime("%Y-%m-%d"),
                })

    df_prodorder = pd.DataFrame(prod_rows)
    df_feed = pd.DataFrame(feed_rows)

    # ---------- 销售订单明细（FIFO 扣成本→毛利）+ 应收 + 回款 ----------
    # 先按 (cid, t) 聚合该客户该月所购成品行
    alloc_by_cm = defaultdict(list)
    for (t, cid, pid, q) in sales_alloc:
        alloc_by_cm[(cid, t)].append((pid, q))

    so_seq = inv_seq = pay_seq = ret_seq = 0
    sale_rows, ar_rows, collect_rows, return_rows = [], [], [], []
    fg_out_cost = defaultdict(lambda: np.zeros(n))   # 功能类别 -> COGS
    revenue_m = np.zeros(n)
    cogs_m = np.zeros(n)
    # 记录每张发票的关键时间/金额，供月末余额与现金流
    invoices = []   # dict

    for (cid, t), items in sorted(alloc_by_cm.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        c = m.cust[cid]
        mon = months[t]
        order_day = mfirst[mon] + pd.Timedelta(days=int(rng.integers(0, 28)))
        ship_day = order_day + pd.Timedelta(days=int(rng.integers(0, 8)))
        bill_day = ship_day + pd.Timedelta(days=int(rng.integers(0, 6)))
        so_seq += 1
        so = f"SO{so_seq:06d}"
        line_no = 0
        order_amt = 0.0
        func_amt = defaultdict(float)
        for (pid, q) in items:
            p = m.prod[pid]
            q = max(1.0, q)
            price = p["std_price"] * float(np.clip(rng.normal(0.97, 0.05), 0.8, 1.05))
            # FIFO 扣减成品库（可能跨批 → 多行）
            remaining = q
            queue = inv_fifo[pid]
            guard = 0
            while remaining > 1e-6 and guard < 1000:
                guard += 1
                if not queue:
                    # 库存不足：补一笔即时批（按标准成本），保证可售
                    queue.append([f"MB-JIT-{pid}-{t}", remaining, p["std_cost"]])
                bid, bq, uc = queue[0]
                take = min(bq, remaining)
                amt = take * price
                gp = (price - uc) * take
                line_no += 1
                sale_rows.append({
                    "销售订单号": so, "订单行号": line_no, "客户编号": cid,
                    "客户名称": c["客户名称"], "客户类型": c["客户类型"],
                    "销售渠道": c["销售渠道"], "成品编号": pid, "成品名称": p["成品名称"],
                    "功能类别": p["func"], "剂型": p["剂型"], "数量": round(take, 2),
                    "销售单价": round(price, 4), "销售金额": round(amt, 2),
                    "销售成本": round(uc * take, 2), "毛利": round(gp, 2),
                    "毛利率": round(gp / amt, 4) if amt else 0.0,
                    "关联生产批次号": bid,
                    "下单日期": order_day.strftime("%Y-%m-%d"),
                    "发货日期": ship_day.strftime("%Y-%m-%d"),
                    "开票日期": bill_day.strftime("%Y-%m-%d"),
                    "销售负责人": c["主责销售负责人"], "区域": c["区域"], "省份": c["省份"],
                    "月份": mon, "季度": _qtr(mon),
                })
                order_amt += amt
                func_amt[p["func"]] += amt
                fg_out_cost[p["func"]][t] += uc * take
                revenue_m[t] += amt
                cogs_m[t] += uc * take
                bq -= take
                remaining -= take
                if bq <= 1e-6:
                    queue.popleft()
                else:
                    queue[0][1] = bq
            # 退货（少量）
            if rng.random() < 0.02:
                ret_seq += 1
                rq = q * float(rng.uniform(0.05, 0.2))
                return_rows.append({
                    "退货单号": f"RT{ret_seq:06d}", "销售订单号": so, "成品编号": pid,
                    "客户编号": cid, "退货数量": round(rq, 2),
                    "退货金额": round(rq * price, 2),
                    "退货日期": (ship_day + pd.Timedelta(days=int(rng.integers(5, 40)))).strftime("%Y-%m-%d"),
                    "退货原因": rng.choice(["质量", "近效期", "滞销", "订单错误", "运输破损"]),
                })
        if order_amt <= 0:
            continue
        # ---- 应收 ----
        term = c["标准信用期天数"]
        due = bill_day + pd.Timedelta(days=term)
        q_c = c["q_c"]
        util = min(1.5, order_amt / max(c["授信额度"], 1))
        # 回款延迟（相对到期日）：多数客户接近到期回款，低 q_c 显著拖期（但不至于无限累积）
        mu = -15 + 45 * (1 - q_c)
        sigma = 10 + 20 * (1 - q_c)
        delay = int(round(rng.normal(mu, sigma)))
        delay = max(delay, -15)
        pay_day = due + pd.Timedelta(days=delay)
        inv = f"INV{so_seq:06d}"
        dom_func = max(func_amt, key=func_amt.get)
        paid = pay_day <= T0
        if paid:
            overdue_days = max((pay_day - due).days, 0)
            last_pay = pay_day
            paid_amt = round(order_amt, 2)
            remain = 0.0
            status = "已结清"
        else:
            overdue_days = max((T0 - due).days, 0)
            last_pay = None
            paid_amt = 0.0
            remain = round(order_amt, 2)
            status = "未结清" if overdue_days <= 0 else "逾期未结"
        is_overdue = "是" if overdue_days > 0 else "否"
        # 坏账：仅真正逾期者按概率（q_c 主导，逾期越久越高）
        bad = 0
        default_month = ""
        if overdue_days > 0:
            p_bad = _sig(-3.2 + 3.2 * (1 - q_c) + 1.2 * (overdue_days > 90)
                         + 0.8 * (util > 0.9) + 0.6 * (c["是否失信被执行人"] == "是"))
            if rng.random() < p_bad:
                bad = 1
                default_month = (due + pd.Timedelta(days=30)).strftime("%Y-%m")
        prov = round(remain * _provision_rate(overdue_days, bad), 2) if remain > 0 else (
            round(order_amt * _provision_rate(overdue_days, bad), 2) if bad else 0.0)
        ar_rows.append({
            "发票编号": inv, "销售订单号": so, "客户编号": cid, "客户名称": c["客户名称"],
            "客户类型": c["客户类型"], "医院等级": c["医院等级"], "销售渠道": c["销售渠道"],
            "区域": c["区域"], "省份": c["省份"], "信用等级": c["信用等级"],
            "成品功能类别": dom_func, "销售负责人": c["主责销售负责人"],
            "合同编号": f"HT{cid}-{mon.replace('-', '')}", "开票日期": bill_day.strftime("%Y-%m-%d"),
            "信用期天数": term, "到期日期": due.strftime("%Y-%m-%d"),
            "发票金额": round(order_amt, 2), "已回款金额": paid_amt, "剩余应收金额": remain,
            "最后回款日期": last_pay.strftime("%Y-%m-%d") if last_pay is not None else "",
            "逾期天数": overdue_days, "是否逾期": is_overdue,
            "逾期区间": _overdue_bucket(overdue_days), "结算状态": status,
            "坏账准备": prov, "坏账标签": bad, "当前日期": C.T0, "月份": mon, "季度": _qtr(mon),
        })
        invoices.append({"inv": inv, "amt": order_amt, "bill": bill_day, "pay": pay_day if paid else None,
                         "remain": remain, "channel": c["销售渠道"], "prov": c["省份"]})
        if paid:
            pay_seq += 1
            collect_rows.append({
                "回款单号": f"RCV{pay_seq:06d}", "客户编号": cid, "客户名称": c["客户名称"],
                "销售渠道": c["销售渠道"], "省份": c["省份"], "发票编号": inv,
                "开票日期": bill_day.strftime("%Y-%m-%d"), "到期日期": due.strftime("%Y-%m-%d"),
                "回款日期": pay_day.strftime("%Y-%m-%d"), "回款金额": round(order_amt, 2),
                "回款方式": rng.choice(C.COLLECT_METHODS), "回款延迟天数": delay,
                "月份": pay_day.strftime("%Y-%m"), "季度": _qtr(pay_day.strftime("%Y-%m")),
            })

    df_sale = pd.DataFrame(sale_rows)
    df_ar = pd.DataFrame(ar_rows)
    df_collect = pd.DataFrame(collect_rows)
    df_return = pd.DataFrame(return_rows)

    # ---------- 采购中药材 + 入库质检 + 应付 + 付款 ----------
    po_seq = ap_seq = pmt_seq = grn_seq = 0
    po_rows, qc_rows, ap_rows, pmt_rows = [], [], [], []
    purch_amt_m = np.zeros(n)             # 采购金额（现金口径）
    raw_in_cost = defaultdict(lambda: np.zeros(n))   # 药材类别 -> 入库成本（投料单价口径，保物料守恒）
    payments = []   # dict for 应付月末余额
    n_price_lines = 0
    n_outliers = 0

    for mid, mm in m.mat.items():
        suppliers = mm["suppliers"]
        raw_stock = raw_usage_qty[mid][0] * 0.5      # 期初安全库存
        for t, mon in enumerate(months):
            usage = raw_usage_qty[mid][t]
            # 维持目标安全库存（产新期多囤），采购量 = 补足到目标，稳态≈消耗（避免无限累积）
            target = usage * 0.5
            if int(mon.split("-")[1]) in (8, 9, 10):
                target = usage * 0.9
            need = max(0.0, usage + target - raw_stock)
            raw_stock = raw_stock + need - usage      # 期末库存
            if need <= 0:
                continue
            unit_feed_price = mm["std_price"] * float(m.mat_price_factor[mid][t])
            raw_in_cost[mm["药材类别"]][t] += need * unit_feed_price
            # 按供应商拆分（主供应商占多数）
            shares = np.array([0.6] + [0.4 / max(1, len(suppliers) - 1)] * (len(suppliers) - 1)) \
                if len(suppliers) > 1 else np.array([1.0])
            for sidx, sid in enumerate(suppliers):
                qty = need * shares[sidx]
                if qty <= 0:
                    continue
                s = m.sup[sid]
                vol = (1 - s["q_s"]) * 0.12
                price = unit_feed_price * float(rng.normal(1.0, vol))
                n_price_lines += 1
                if rng.random() < 0.04:            # 价格离群点（>3σ）
                    price *= float(rng.choice([rng.uniform(1.35, 1.8), rng.uniform(0.4, 0.6)]))
                    n_outliers += 1
                price = max(price, mm["std_price"] * 0.2)
                amt = qty * price
                po_seq += 1
                po = f"PO{po_seq:06d}"
                order_day = mfirst[mon] + pd.Timedelta(days=int(rng.integers(0, 25)))
                lead = int(rng.integers(7, 21))
                eta = order_day + pd.Timedelta(days=lead)
                # 到货延迟由 q_s 驱动；准时率 高q_s≈90%+、低q_s≈60%（PRD §8.2）
                arr_delay = int(round(rng.normal(2 - 10 * s["q_s"], 4)))
                ata = eta + pd.Timedelta(days=max(arr_delay, -10))
                pay_due = ata + pd.Timedelta(days=s["约定付款账期"])
                po_rows.append({
                    "采购订单号": po, "订单行号": 1, "供应商编号": sid, "供应商名称": s["供应商名称"],
                    "中药材编号": mid, "中药材名称": mm["中药材名称"], "药材类别": mm["药材类别"],
                    "是否贵细稀缺": mm["是否贵细稀缺"], "采购数量": round(qty, 3),
                    "含税单价": round(price, 4), "采购金额": round(amt, 2),
                    "道地产区": mm["道地产区"], "下单日期": order_day.strftime("%Y-%m-%d"),
                    "约定到货日期": eta.strftime("%Y-%m-%d"), "实际到货日期": ata.strftime("%Y-%m-%d"),
                    "约定付款日期": pay_due.strftime("%Y-%m-%d"), "采购员": f"PUR{rng.integers(1,9):02d}",
                    "月份": mon, "季度": _qtr(mon),
                })
                purch_amt_m[t] += amt
                # 入库质检
                grn_seq += 1
                lot = f"LOT{grn_seq:06d}"
                on_time = "是" if (ata - eta).days <= 0 else "否"
                bad_rate = max(0.0, rng.normal((1 - s["q_s"]) * 0.06, 0.02))
                bad_qty = qty * bad_rate
                pass_rate = 1 - bad_rate
                content = float(np.clip(rng.normal(0.6 + 0.4 * s["q_s"], 0.05), 0.3, 1.0)) * 100
                nongan = "超标" if rng.random() < (1 - s["q_s"]) * 0.05 else "合格"
                heavy = "超标" if rng.random() < (1 - s["q_s"]) * 0.04 else "合格"
                if nongan == "超标" or heavy == "超标":
                    concl = "退货"
                elif bad_rate > 0.05:
                    concl = "让步接收"
                else:
                    concl = "合格"
                qc_rows.append({
                    "入库单号": lot, "采购订单号": po, "中药材编号": mid, "供应商编号": sid,
                    "药材入库批号": lot, "实际到货日期": ata.strftime("%Y-%m-%d"),
                    "约定到货日期": eta.strftime("%Y-%m-%d"), "到货延迟天数": (ata - eta).days,
                    "是否准时": on_time, "入库数量": round(qty, 3), "不合格数量": round(bad_qty, 3),
                    "性状检验": "合格", "水分": round(float(rng.uniform(5, 13)), 2),
                    "灰分": round(float(rng.uniform(1, 6)), 2),
                    "有效成分含量测定": round(content, 2), "农药残留检验": nongan,
                    "重金属及有害元素": heavy, "质量合格率": round(pass_rate, 4),
                    "质检结论": concl,
                })
                # 应付 + 付款
                ap_seq += 1
                apno = f"AP{ap_seq:06d}"
                # 我方付款：履约差/低q_s 易被押款；否则按期
                pdelay = int(round(rng.normal(2 + (1 - s["q_s"]) * 10, 6)))
                pdelay = max(pdelay, -5)
                pday = pay_due + pd.Timedelta(days=pdelay)
                ap_paid = pday <= T0
                if ap_paid:
                    paid_amt = round(amt, 2); remain = 0.0; status = "已结清"
                    last_pay = pday
                else:
                    paid_amt = 0.0; remain = round(amt, 2)
                    status = "未付" if (T0 - pay_due).days <= 0 else "部分"
                    last_pay = None
                ap_overdue = "是" if (ap_paid and pdelay > 0) or ((not ap_paid) and (T0 - pay_due).days > 0) else "否"
                ap_rows.append({
                    "应付单号": apno, "采购订单号": po, "供应商编号": sid, "供应商名称": s["供应商名称"],
                    "应付金额": round(amt, 2), "已付金额": paid_amt, "剩余应付": remain,
                    "账期天数": s["约定付款账期"], "到期日期": pay_due.strftime("%Y-%m-%d"),
                    "最后付款日期": last_pay.strftime("%Y-%m-%d") if last_pay is not None else "",
                    "付款延迟天数": pdelay, "是否逾期付款": ap_overdue, "结算状态": status,
                    "月份": mon, "季度": _qtr(mon),
                })
                payments.append({"amt": amt, "due": pay_due, "pay": pday if ap_paid else None,
                                 "remain": remain, "cate": s["供应商类别"]})
                if ap_paid:
                    pmt_seq += 1
                    pmt_rows.append({
                        "付款单号": f"PMT{pmt_seq:06d}", "供应商编号": sid, "应付单号": apno,
                        "付款日期": pday.strftime("%Y-%m-%d"), "付款金额": round(amt, 2),
                        "付款方式": rng.choice(C.PAY_METHODS), "付款延迟天数": pdelay,
                        "月份": pday.strftime("%Y-%m"), "季度": _qtr(pday.strftime("%Y-%m")),
                    })

    df_po = pd.DataFrame(po_rows)
    df_qc = pd.DataFrame(qc_rows)
    df_ap = pd.DataFrame(ap_rows)
    df_pmt = pd.DataFrame(pmt_rows)

    # ---------- 库存月度（三段）----------
    inv_rows = []
    # 原料：按药材类别
    for cate in sorted(set(mm["药材类别"] for mm in m.mat.values())):
        opening = float(raw_usage_cost[cate][0]) * 0.4
        for t, mon in enumerate(months):
            inflow = float(raw_in_cost[cate][t]); outflow = float(raw_usage_cost[cate][t])
            closing = max(0.0, opening + inflow - outflow)
            turn = closing / outflow * C.CALC_DAYS_MONTH if outflow > 0 else np.nan
            inv_rows.append({"月份": mon, "库存类型": "原料(中药材)", "物料或成品类别": cate,
                             "期初金额": round(opening, 2), "入库金额": round(inflow, 2),
                             "出库金额": round(outflow, 2), "期末金额": round(closing, 2),
                             "周转天数": round(turn, 2) if not np.isnan(turn) else ""})
            opening = closing
    # 在制：按月（投产成本入、完工成本出，留 10% 在制）
    wip_open = 0.0
    for t, mon in enumerate(months):
        started = float(sum(raw_usage_cost[ct][t] for ct in raw_usage_cost)) + float(prod_labor_oh[t])
        completed = wip_open + started * 0.9
        wip_close = max(0.0, wip_open + started - completed)
        turn = wip_close / completed * C.CALC_DAYS_MONTH if completed > 0 else np.nan
        inv_rows.append({"月份": mon, "库存类型": "在制品", "物料或成品类别": "在制",
                         "期初金额": round(wip_open, 2), "入库金额": round(started, 2),
                         "出库金额": round(completed, 2), "期末金额": round(wip_close, 2),
                         "周转天数": round(turn, 2) if not np.isnan(turn) else ""})
        wip_open = wip_close
    # 成品：按功能类别
    for func in sorted(set(p["func"] for p in m.prod.values())):
        opening = float(fg_out_cost[func][0]) * 0.5
        for t, mon in enumerate(months):
            inflow = float(fg_in_cost[func][t]); outflow = float(fg_out_cost[func][t])
            closing = max(0.0, opening + inflow - outflow)
            turn = closing / outflow * C.CALC_DAYS_MONTH if outflow > 0 else np.nan
            inv_rows.append({"月份": mon, "库存类型": "成品", "物料或成品类别": func,
                             "期初金额": round(opening, 2), "入库金额": round(inflow, 2),
                             "出库金额": round(outflow, 2), "期末金额": round(closing, 2),
                             "周转天数": round(turn, 2) if not np.isnan(turn) else ""})
            opening = closing
    df_inv = pd.DataFrame(inv_rows)

    # ---------- 月末应收/应付余额、回款/付款额 ----------
    coll_by_m = np.zeros(n); pay_by_m = np.zeros(n)
    ar_close = np.zeros(n); ap_close = np.zeros(n)
    for t, mon in enumerate(months):
        me = mlast[mon]
        for iv in invoices:
            if iv["bill"] <= me and (iv["pay"] is None or iv["pay"] > me):
                ar_close[t] += iv["amt"]
            if iv["pay"] is not None and iv["pay"].strftime("%Y-%m") == mon:
                coll_by_m[t] += iv["amt"]
        for pm in payments:
            # 应付在到货后产生，近似用 due 之前一段视为存在；用 due<=me 且未付视为余额
            if pm["due"] <= me + pd.Timedelta(days=120) and (pm["pay"] is None or pm["pay"] > me) and pm["due"] >= mfirst[months[0]]:
                ap_close[t] += pm["remain"] if pm["pay"] is None else pm["amt"]
            if pm["pay"] is not None and pm["pay"].strftime("%Y-%m") == mon:
                pay_by_m[t] += pm["amt"]

    # ---------- 财务月度 + 现金流 ----------
    fin_rows, cf_rows = [], []
    cash = 5_000_0000.0   # 期初现金 5000 万
    inv_close_total = np.zeros(n)
    # 预存每月三段期末合计
    tmp = df_inv.groupby("月份")["期末金额"].sum()
    for t, mon in enumerate(months):
        inv_close_total[t] = float(tmp.get(mon, 0.0))
    for t, mon in enumerate(months):
        rev = float(revenue_m[t]); cost = float(cogs_m[t])
        gp = rev - cost
        exp = rev * float(np.clip(rng.normal(0.18, 0.01), 0.14, 0.22))
        npft = gp - exp
        ar_b = float(ar_close[t]); ap_b = float(ap_close[t]); invb = inv_close_total[t]
        dso = round(ar_b / rev * C.CALC_DAYS_MONTH, 2) if rev > 0 else np.nan
        dpo = round(ap_b / cost * C.CALC_DAYS_MONTH, 2) if cost > 0 else np.nan
        dio = round(invb / cost * C.CALC_DAYS_MONTH, 2) if cost > 0 else np.nan
        # CCC 由已舍入分量计算，保证 CCC=DSO+DIO-DPO 自洽
        ccc = round(dso + dio - dpo, 2) if not (np.isnan(dso) or np.isnan(dio) or np.isnan(dpo)) else np.nan
        op_cf = coll_by_m[t] - pay_by_m[t] - exp - float(prod_labor_oh[t])
        inv_cf = -float(rng.uniform(50, 300)) * 1e4
        fin_cf = float(rng.uniform(-200, 300)) * 1e4
        cash += op_cf + inv_cf + fin_cf
        fin_rows.append({
            "月份": mon, "营业收入": round(rev, 2), "营业成本": round(cost, 2),
            "毛利": round(gp, 2), "毛利率": round(gp / rev, 4) if rev else 0.0,
            "期间费用": round(exp, 2), "期间费用率": round(exp / rev, 4) if rev else 0.0,
            "净利润": round(npft, 2), "净利率": round(npft / rev, 4) if rev else 0.0,
            "期末应收余额": round(ar_b, 2), "期末应付余额": round(ap_b, 2),
            "期末原料存货": round(float(df_inv[(df_inv.月份 == mon) & (df_inv.库存类型 == "原料(中药材)")]["期末金额"].sum()), 2),
            "期末在制存货": round(float(df_inv[(df_inv.月份 == mon) & (df_inv.库存类型 == "在制品")]["期末金额"].sum()), 2),
            "期末成品存货": round(float(df_inv[(df_inv.月份 == mon) & (df_inv.库存类型 == "成品")]["期末金额"].sum()), 2),
            "期末现金余额": round(cash, 2), "应收应付净头寸": round(ar_b - ap_b, 2),
            "DSO": round(dso, 2) if not np.isnan(dso) else "",
            "DPO": round(dpo, 2) if not np.isnan(dpo) else "",
            "DIO": round(dio, 2) if not np.isnan(dio) else "",
            "CCC": round(ccc, 2) if not np.isnan(ccc) else "",
        })
        cf_rows.append({
            "月份": mon, "经营活动现金流": round(op_cf, 2),
            "投资活动现金流": round(inv_cf, 2), "筹资活动现金流": round(fin_cf, 2),
            "现金净增加额": round(op_cf + inv_cf + fin_cf, 2), "期末现金余额": round(cash, 2),
        })
    df_fin = pd.DataFrame(fin_rows)
    df_cf = pd.DataFrame(cf_rows)

    # ---------- 月度 DSO / DPO ----------
    dso_rows = []
    if not df_ar.empty:
        df_ar["_bill_m"] = pd.to_datetime(df_ar["开票日期"]).dt.strftime("%Y-%m")
    for t, mon in enumerate(months):
        for ch in C.SALES_CHANNELS:
            sub = df_sale[(df_sale.月份 == mon) & (df_sale.销售渠道 == ch)]
            sales_amt = float(sub["销售金额"].sum())
            coll = float(df_collect[(df_collect.月份 == mon) & (df_collect.销售渠道 == ch)]["回款金额"].sum()) if not df_collect.empty else 0.0
            ar_end = float(df_ar[(df_ar.销售渠道 == ch) & (df_ar._bill_m <= mon)]["剩余应收金额"].sum()) if not df_ar.empty else 0.0
            if sales_amt <= 0 and ar_end <= 0:
                continue
            dso = ar_end / sales_amt * C.CALC_DAYS_MONTH if sales_amt > 0 else ""
            dso_rows.append({"月份": mon, "销售渠道": ch, "省份": "合计",
                             "销售额": round(sales_amt, 2), "当月回款额": round(coll, 2),
                             "期末应收账款": round(ar_end, 2),
                             "DSO": round(dso, 2) if dso != "" else "", "计算天数": C.CALC_DAYS_MONTH})
    df_dso = pd.DataFrame(dso_rows)

    dpo_rows = []
    if not df_po.empty:
        sup_cate_map = {sid: s["供应商类别"] for sid, s in m.sup.items()}
        df_po["_cate"] = df_po["供应商编号"].map(sup_cate_map)
        df_ap["_cate"] = df_ap["供应商编号"].map(sup_cate_map)
        df_ap["_due_m"] = pd.to_datetime(df_ap["到期日期"]).dt.strftime("%Y-%m")
    for t, mon in enumerate(months):
        for cate in C.SUPPLIER_CATES:
            purch = float(df_po[(df_po.月份 == mon) & (df_po._cate == cate)]["采购金额"].sum()) if not df_po.empty else 0.0
            pay = float(df_pmt[(df_pmt.月份 == mon) & (df_pmt["供应商编号"].map(lambda s: m.sup.get(s, {}).get("供应商类别")) == cate)]["付款金额"].sum()) if not df_pmt.empty else 0.0
            ap_end = float(df_ap[(df_ap._cate == cate) & (df_ap._due_m <= mon)]["剩余应付"].sum()) if not df_ap.empty else 0.0
            if purch <= 0 and ap_end <= 0:
                continue
            dpo = ap_end / purch * C.CALC_DAYS_MONTH if purch > 0 else ""
            dpo_rows.append({"月份": mon, "供应商类别": cate, "采购额": round(purch, 2),
                             "当月付款额": round(pay, 2), "期末应付账款": round(ap_end, 2),
                             "DPO": round(dpo, 2) if dpo != "" else "", "计算天数": C.CALC_DAYS_MONTH})
    df_dpo = pd.DataFrame(dpo_rows)

    # ---------- 客户授信与信用变更（SCD）----------
    credit_rows = []
    for cid, c in m.cust.items():
        base = pd.Timestamp("2023-01-01")
        credit_rows.append({"客户编号": cid, "变更日期": base.strftime("%Y-%m-%d"),
                            "授信额度": c["授信额度"], "信用等级": c["信用等级"], "变更原因": "年度评审"})
        for yr in (2024, 2025):
            change = float(rng.choice([1.0, 1.0, 1.1, 0.9]))
            credit_rows.append({"客户编号": cid, "变更日期": f"{yr}-01-01",
                                "授信额度": round(c["授信额度"] * change, 2),
                                "信用等级": c["信用等级"],
                                "变更原因": "合作良好上调" if change > 1 else ("逾期下调" if change < 1 else "年度评审")})
        if c["q_c"] < 0.45 and rng.random() < 0.5:
            credit_rows.append({"客户编号": cid, "变更日期": f"2024-{rng.integers(3,11):02d}-15",
                                "授信额度": round(c["授信额度"] * 0.7, 2), "信用等级": c["信用等级"],
                                "变更原因": "风险预警下调"})
    df_credit = pd.DataFrame(credit_rows)

    # ---------- 供应商风险 ----------
    risk_rows = []
    if not df_qc.empty:
        ontime = df_qc.groupby("供应商编号")["是否准时"].apply(lambda s: (s == "是").mean())
        passrate = df_qc.groupby("供应商编号")["质量合格率"].mean()
    else:
        ontime = passrate = pd.Series(dtype=float)
    purch_by_sup = df_po.groupby("供应商编号")["采购金额"].sum() if not df_po.empty else pd.Series(dtype=float)
    total_purch = float(purch_by_sup.sum()) if len(purch_by_sup) else 1.0
    price_vol = {}
    if not df_po.empty:
        for sid, g in df_po.groupby("供应商编号"):
            price_vol[sid] = float(g["含税单价"].std() / (g["含税单价"].mean() + 1e-9))
    for sid, s in m.sup.items():
        ot = float(ontime.get(sid, 0.9)); pr = float(passrate.get(sid, 0.95))
        pv = float(price_vol.get(sid, 0.1))
        conc = float(purch_by_sup.get(sid, 0.0)) / total_purch
        perf = ot * 100; qual = pr * 100; pvs = max(0, 100 - pv * 200)
        judicial = "是" if rng.random() < 0.05 else "否"
        score = perf * 0.4 + qual * 0.4 + pvs * 0.2
        level = "高" if (score < 70 or s["是否独家稀缺供应"] == "是" or judicial == "是") else ("中" if score < 85 else "低")
        risk_rows.append({"供应商编号": sid, "履约评分": round(perf, 2), "质量评分": round(qual, 2),
                          "价格波动评分": round(pvs, 2), "采购集中度占比": round(conc, 4),
                          "是否独家稀缺": s["是否独家稀缺供应"], "司法/黑名单标记": judicial,
                          "风险等级": level})
    df_suprisk = pd.DataFrame(risk_rows)

    # ---------- 主体真值表 ----------
    truth_rows = []
    bad_by_cust = df_ar.groupby("客户编号")["坏账标签"].max() if not df_ar.empty else pd.Series(dtype=int)
    for cid, c in m.cust.items():
        truth_rows.append({"主体类型": "客户", "主体编号": cid, "信用质量真值q_c": round(c["q_c"], 4),
                           "供应商质量真值q_s": "", "真实坏账倾向": round(1 - c["q_c"], 4),
                           "真实违约月份": ""})
    for sid, s in m.sup.items():
        truth_rows.append({"主体类型": "供应商", "主体编号": sid, "信用质量真值q_c": "",
                           "供应商质量真值q_s": round(s["q_s"], 4), "真实坏账倾向": "",
                           "真实违约月份": ""})
    df_truth = pd.DataFrame(truth_rows)

    # 清理临时列
    for d in (df_ar, df_po, df_ap):
        for col in ("_bill_m", "_cate", "_due_m"):
            if col in d.columns:
                d.drop(columns=[col], inplace=True)

    return {
        "采购订单明细表": df_po, "入库质检表": df_qc, "应付账款明细表": df_ap, "付款记录表": df_pmt,
        "生产订单表": df_prodorder, "投料明细表": df_feed,
        "销售订单明细表": df_sale, "应收账款明细表": df_ar, "历史回款记录表": df_collect,
        "销售退货表": df_return, "库存月度表": df_inv, "财务月度汇总表": df_fin,
        "现金流量月度表": df_cf, "月度应收账款周转天数": df_dso, "月度应付账款周转天数": df_dpo,
        "客户授信与信用变更表": df_credit, "供应商风险表": df_suprisk,
        "_truth": df_truth,
        "_stats": {"price_lines": n_price_lines, "price_outliers": n_outliers,
                   "tycoon": tycoon, "growth": growth},
    }
