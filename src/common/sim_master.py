# -*- coding: utf-8 -*-
"""主数据 / 维度表 / 隐变量 / 价格指数生成（PRD 01 §4、§8）。

返回一个 Master 容器，供 sim_transactions 使用；同时各表 DataFrame 落盘由 simulate_data 统一写。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from . import sim_config as C


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


@dataclass
class Master:
    months: list                      # ['2023-01', ...] 36
    month_first: dict                 # month -> Timestamp(首日)
    month_last: dict                  # month -> Timestamp(末日)
    df_calendar: pd.DataFrame
    df_customer: pd.DataFrame
    df_supplier: pd.DataFrame
    df_material: pd.DataFrame
    df_product: pd.DataFrame
    df_bom: pd.DataFrame
    df_price_index: pd.DataFrame
    # 辅助结构
    cust: dict = field(default_factory=dict)        # 客户编号 -> attr dict
    sup: dict = field(default_factory=dict)          # 供应商编号 -> attr dict
    mat: dict = field(default_factory=dict)          # 中药材编号 -> attr dict
    prod: dict = field(default_factory=dict)         # 成品编号 -> attr dict
    bom: dict = field(default_factory=dict)          # 成品编号 -> [(药材编号, 单位投料量)]
    mat_price_factor: dict = field(default_factory=dict)   # 药材编号 -> np.array(36) 价格因子
    salespersons: list = field(default_factory=list)


def _build_months():
    pr = pd.period_range(C.START_MONTH, C.END_MONTH, freq="M")
    months = [str(p) for p in pr]
    mfirst = {str(p): p.to_timestamp(how="start").normalize() for p in pr}
    mlast = {str(p): p.to_timestamp(how="end").normalize() for p in pr}
    return months, mfirst, mlast


def _build_calendar(months, mfirst, mlast):
    days = pd.date_range(mfirst[months[0]], mlast[months[-1]], freq="D")
    holidays = set()
    for y in (2023, 2024, 2025):
        for md in [(1, 1), (5, 1), (5, 2), (5, 3), (10, 1), (10, 2), (10, 3),
                   (10, 4), (10, 5), (10, 6), (10, 7)]:
            holidays.add(pd.Timestamp(y, md[0], md[1]))
        # 春节（近似：2023-01-22 起、2024-02-10 起、2025-01-29 起，各7天）
        sf = {2023: pd.Timestamp(2023, 1, 22), 2024: pd.Timestamp(2024, 2, 10),
              2025: pd.Timestamp(2025, 1, 29)}[y]
        for k in range(7):
            holidays.add(sf + pd.Timedelta(days=k))

    def season_tag(m):
        if m in (11, 12, 1, 2):
            return "冬季心脑血管旺季"
        if m in (6, 7, 8):
            return "夏季祛暑"
        if m in (3, 4):
            return "呼吸道高发期"
        return "平季"

    rows = []
    for d in days:
        rows.append({
            "日期": d.strftime("%Y-%m-%d"), "年": d.year, "月": d.month,
            "季": (d.month - 1) // 3 + 1, "周": int(d.isocalendar().week),
            "星期": d.weekday() + 1, "月份": d.strftime("%Y-%m"),
            "是否节假日": "是" if (d in holidays or d.weekday() >= 5) else "否",
            "是否月末": "是" if d == mlast[d.strftime("%Y-%m")] else "否",
            "是否季末": "是" if (d.month in (3, 6, 9, 12) and d == mlast[d.strftime("%Y-%m")]) else "否",
            "节气": "",  # 简化留空
            "是否药材产新期": "是" if d.month in (8, 9, 10) else "否",
            "销售旺季标记": season_tag(d.month),
        })
    return pd.DataFrame(rows)


def _build_salespersons(n=15):
    return [f"EMP{ i+1:02d}" for i in range(n)]


def _build_suppliers(rng):
    rows, sup = [], {}
    # 集团：让 6 家供应商分属 2 个集团（穿透集中度）
    group_assign = {}
    grp_members = rng.choice(range(C.N_SUPPLIERS), size=6, replace=False)
    for i, m in enumerate(grp_members):
        group_assign[int(m)] = f"SG{ (i // 3) + 1:04d}"
    for i in range(C.N_SUPPLIERS):
        sid = f"S{ i+1:04d}"
        cate = C.SUPPLIER_CATES[rng.integers(0, len(C.SUPPLIER_CATES))]
        daodi = "是" if rng.random() < 0.45 else "否"
        # q_s：GAP/道地/高评级 → 高
        base = {"GAP种植基地": 0.78, "中药材专业市场": 0.6,
                "产地贸易商": 0.5, "进口代理": 0.62}[cate]
        base += 0.12 if daodi == "是" else 0.0
        q_s = _clip01(rng.normal(base, 0.1))
        rating = ("A" if q_s > 0.78 else "B" if q_s > 0.62 else "C" if q_s > 0.45 else "D")
        province = C.DAODI_REGIONS[rng.integers(0, len(C.DAODI_REGIONS))]
        account_period = int(rng.choice([30, 45, 60, 75, 90, 120]))
        years = int(rng.integers(1, 18))
        cap = round(float(rng.uniform(500, 20000)) * 1e4, 2)
        grp = group_assign.get(i, sid)
        rec = {
            "供应商编号": sid, "供应商名称": f"{province}中药材供应商{i+1:02d}",
            "供应商类别": cate, "主营药材类别": "", "是否道地产区": daodi,
            "区域": province, "省份": province, "供应商评级": rating,
            "合作年限": years, "注册资本": cap, "约定付款账期": account_period,
            "是否独家稀缺供应": "否", "所属集团编号": grp,
            "首次合作日期": (pd.Timestamp(C.T0) - pd.Timedelta(days=int(years * 365))).strftime("%Y-%m-%d"),
        }
        rows.append(rec)
        sup[sid] = {**rec, "q_s": q_s}
    return pd.DataFrame(rows), sup


def _build_materials(rng, sup):
    rows, mat = [], {}
    names = list(C.DRT_MATERIALS)
    # 补足到 N_MATERIALS
    fillers = ["附子", "肉桂", "白芍", "桔梗", "麦冬", "五味子", "酸枣仁", "远志",
               "石菖蒲", "天麻", "钩藤", "决明子", "菊花", "桑叶", "荆芥", "防风",
               "羌活", "独活", "秦艽", "威灵仙", "桃仁", "红花", "赤芍", "牡丹皮",
               "玄参", "知母", "黄柏", "苍术", "厚朴", "半夏", "天南星", "贝母",
               "瓜蒌", "枳实", "木香", "砂仁", "山药", "莲子", "芡实", "薏苡仁"]
    fi = 0
    while len(names) < C.N_MATERIALS:
        nm = fillers[fi % len(fillers)] + ("" if fi < len(fillers) else str(fi))
        names.append((nm, C.MATERIAL_CATES[rng.integers(0, 6)], False))  # 非贵细
        fi += 1
    names = names[:C.N_MATERIALS]

    sup_ids = list(sup.keys())
    for i, (nm, cate, guixi) in enumerate(names):
        mid = f"M{ i+1:04d}"
        # 标准采购单价：贵细药材高数个量级（元/单位）
        if guixi:
            unit = "g"
            price = round(float(rng.uniform(20, 400)), 2)         # 元/g
            n_alt = 1 if rng.random() < 0.6 else 2                # 多为独家
        else:
            unit = "kg"
            price = round(float(rng.uniform(20, 600)), 2)          # 元/kg
            n_alt = int(rng.integers(2, 4))                        # 2~3 家
        suppliers = list(rng.choice(sup_ids, size=min(n_alt, len(sup_ids)), replace=False))
        main_sup = suppliers[0]
        rec = {
            "中药材编号": mid, "中药材名称": nm, "药材类别": cate,
            "是否贵细稀缺": "是" if guixi else "否",
            "道地产区": C.DAODI_REGIONS[rng.integers(0, len(C.DAODI_REGIONS))],
            "计量单位": unit, "标准采购单价": price,
            "保质期月数": int(rng.choice([12, 18, 24, 36])),
            "主供应商编号": main_sup, "备选供应商数": len(suppliers),
            "可替代中药材编号": "",   # 稍后回填
        }
        rows.append(rec)
        mat[mid] = {**rec, "guixi": guixi, "suppliers": suppliers, "std_price": price}
    df = pd.DataFrame(rows)
    # 可替代药材：同类别内随机配对（部分）
    ids = list(mat.keys())
    by_cate = {}
    for mid, m in mat.items():
        by_cate.setdefault(m["药材类别"], []).append(mid)
    for mid, m in mat.items():
        peers = [x for x in by_cate[m["药材类别"]] if x != mid]
        if peers and rng.random() < 0.4:
            alt = peers[rng.integers(0, len(peers))]
            m["可替代中药材编号"] = alt
            df.loc[df["中药材编号"] == mid, "可替代中药材编号"] = alt
    # 标记独家供应（贵细且仅1家）→ 供应商 是否独家
    for mid, m in mat.items():
        if m["guixi"] and len(m["suppliers"]) == 1:
            sup[m["suppliers"][0]]["是否独家稀缺供应"] = "是"
    return df, mat


def _build_products(rng, mat):
    rows, prod, bom = [], {}, {}
    items = list(C.DRT_PRODUCTS)
    extra_funcs = C.FUNC_CATES
    k = 0
    while len(items) < C.N_PRODUCTS:
        items.append((f"中成药制剂{k+1:02d}", C.DOSAGE_FORMS[rng.integers(0, len(C.DOSAGE_FORMS))],
                      extra_funcs[rng.integers(0, len(extra_funcs))], rng.random() < 0.15))
        k += 1
    items = items[:C.N_PRODUCTS]

    guixi_ids = [mid for mid, m in mat.items() if m["guixi"]]
    normal_ids = [mid for mid, m in mat.items() if not m["guixi"]]
    # 贵细药材名 → 编号（用于按产品名强制纳入，保证 BOM 与产品名一致，如安宫牛黄丸必含牛黄）
    guixi_name2id = {m["中药材名称"]: mid for mid, m in mat.items() if m["guixi"]}

    for i, (nm, form, func, has_guixi) in enumerate(items):
        pid = f"P{ i+1:04d}"
        # BOM：5~15 味；含贵细则至少 1 味贵细
        n_mat = int(rng.integers(5, 16))
        chosen = list(rng.choice(normal_ids, size=min(n_mat, len(normal_ids)), replace=False))
        if has_guixi:
            # 优先：产品名中出现的贵细药材必入（牛黄丸→牛黄、麝香保心丸→麝香…），保证名实一致与冲击可传导
            named = [gid for gname, gid in guixi_name2id.items() if gname in nm]
            forced = named if named else [guixi_ids[rng.integers(0, len(guixi_ids))]]
            for k_, g in enumerate(forced):
                if g not in chosen:
                    chosen[k_ if k_ < len(chosen) else 0] = g
        recipe = []
        药材成本 = 0.0   # 每 1000 单位成品的药材成本
        for j, mid in enumerate(chosen):
            m = mat[mid]
            # 单位投料量：贵细少量(g)，普通较多
            if m["guixi"]:
                qty = round(float(rng.uniform(2, 30)), 3)        # g / 1000 单位
            else:
                qty = round(float(rng.uniform(0.5, 8)), 3)       # kg / 1000 单位
            recipe.append((mid, qty))
            药材成本 += qty * m["std_price"]
            bom.setdefault(pid, [])
        bom[pid] = recipe
        # 标准生产成本 = 药材成本 + 人工 + 制造费用（按药材成本加成），换算到单位
        unit_mat_cost = 药材成本 / 1000.0
        labor = unit_mat_cost * float(rng.uniform(0.15, 0.35))
        oh = unit_mat_cost * float(rng.uniform(0.10, 0.30))
        std_cost = round(unit_mat_cost + labor + oh, 4)
        margin = float(rng.uniform(0.25, 0.55))
        std_price = round(std_cost / (1 - margin), 4)
        rec = {
            "成品编号": pid, "成品名称": nm, "剂型": form, "功能类别": func,
            "规格": f"{int(rng.choice([10,12,24,36,48,60]))}{'丸' if '丸' in form else '支' if '液' in form else '袋'}/盒",
            "是否处方药": C.RX_TYPES[rng.integers(0, len(C.RX_TYPES))],
            "国药准字号": f"国药准字Z{rng.integers(10000000, 99999999)}",
            "标准生产成本": std_cost, "标准出厂价": std_price,
            "含贵细药材": "是" if has_guixi else "否",
            "上市年份": int(rng.integers(1995, 2020)),
        }
        rows.append(rec)
        prod[pid] = {**rec, "has_guixi": has_guixi, "std_cost": std_cost,
                     "std_price": std_price, "func": func,
                     "labor_ratio": labor / unit_mat_cost if unit_mat_cost else 0.2,
                     "oh_ratio": oh / unit_mat_cost if unit_mat_cost else 0.15}
    return pd.DataFrame(rows), prod, bom


def _build_bom_df(bom, mat):
    rows = []
    for pid, recipe in bom.items():
        main_marked = False
        for j, (mid, qty) in enumerate(recipe):
            m = mat[mid]
            is_main = "是" if (not main_marked and (m["guixi"] or j == 0)) else "否"
            if is_main == "是":
                main_marked = True
            rows.append({
                "成品编号": pid, "中药材编号": mid, "中药材名称": m["中药材名称"],
                "单位投料量": qty, "计量单位": m["计量单位"], "是否主料": is_main,
            })
    return pd.DataFrame(rows)


def _build_customers(rng, salespersons):
    rows, cust = [], {}
    # 集团：约 20% 客户进入集团，每组 2~5 家
    group_map = {}
    n_in_group = int(C.N_CUSTOMERS * 0.20)
    idxs = list(rng.choice(range(C.N_CUSTOMERS), size=n_in_group, replace=False))
    gi = 0
    while idxs:
        size = min(int(rng.integers(2, 6)), len(idxs))
        members, idxs = idxs[:size], idxs[size:]
        gid = f"CG{gi+1:04d}"
        for m in members:
            group_map[int(m)] = gid
        gi += 1

    type_grade_q = {
        "公立医院": 0.78, "民营医院": 0.55, "连锁药店": 0.6,
        "医药商业公司": 0.65, "区域代理": 0.5,
    }
    for i in range(C.N_CUSTOMERS):
        cid = f"C{ i+1:04d}"
        ctype = C.CUSTOMER_TYPES[rng.integers(0, len(C.CUSTOMER_TYPES))]
        if ctype in ("公立医院", "民营医院"):
            grade = C.HOSPITAL_GRADES[rng.integers(0, len(C.HOSPITAL_GRADES))]
            channel = "医院"
            tier = "终端医院"
        elif ctype == "连锁药店":
            grade = "—"; channel = "零售药店"; tier = "终端药店"
        elif ctype == "医药商业公司":
            grade = "—"; channel = "商业批发"; tier = "一级商业"
        else:
            grade = "—"; channel = "商业批发"; tier = "二级分销"
        size = C.COMPANY_SIZES[rng.integers(0, len(C.COMPANY_SIZES))]
        years = int(rng.integers(1, 16))
        # q_c：类型基线 + 等级/规模/合作年限/信用 调整
        q = type_grade_q[ctype]
        if grade == "三级甲等":
            q += 0.12
        elif grade == "三级":
            q += 0.06
        elif grade in ("二级", "一级"):
            q -= 0.05
        q += {"大型": 0.08, "中型": 0.0, "小型": -0.08}[size]
        q += min(years, 15) / 15 * 0.08
        q = _clip01(rng.normal(q, 0.08))
        # 信用等级由 q 派生（带噪声）
        gi2 = int(_clip01(1 - q) * len(C.CREDIT_GRADES))
        gi2 = min(len(C.CREDIT_GRADES) - 1, max(0, gi2 + int(rng.integers(-1, 2))))
        credit = C.CREDIT_GRADES[gi2]
        term = {"公立医院": (90, 180), "民营医院": (60, 150), "连锁药店": (30, 60),
                "医药商业公司": (60, 120), "区域代理": (60, 120)}[ctype]
        credit_period = int(rng.integers(term[0], term[1] + 1))
        annual = round(float(rng.uniform(50, 1500)) * 1e4 * {"大型": 2.2, "中型": 1.0, "小型": 0.4}[size], 2)
        credit_limit = round(annual * float(rng.uniform(0.2, 0.5)), 2)
        prov = C.PROVINCES[rng.integers(0, len(C.PROVINCES))]
        defaulter = "是" if rng.random() < (0.05 if q < 0.45 else 0.02) else "否"
        rec = {
            "客户编号": cid, "客户名称": f"{prov}{ctype}{i+1:03d}", "行业": "医疗卫生",
            "区域": prov, "省份": prov, "信用等级": credit, "公司规模": size,
            "注册资本": round(float(rng.uniform(100, 50000)) * 1e4, 2),
            "成立年份": int(2026 - rng.integers(years, years + 20)), "合作年限": years,
            "年度订单金额": annual, "客户类型": ctype, "医院等级": grade,
            "销售渠道": channel, "授信额度": credit_limit, "标准信用期天数": credit_period,
            "首次合作日期": (pd.Timestamp(C.T0) - pd.Timedelta(days=int(years * 365))).strftime("%Y-%m-%d"),
            "所属集团编号": group_map.get(i, cid),
            "主责销售负责人": salespersons[rng.integers(0, len(salespersons))],
            "客户分销层级": tier, "上级供货客户编号": "",
            "是否失信被执行人": defaulter,
        }
        rows.append(rec)
        cust[cid] = {**rec, "q_c": q}
    # 上级供货客户：部分终端指向 一级商业/二级分销
    parents = [cid for cid, c in cust.items() if c["客户分销层级"] in ("一级商业", "二级分销")]
    if parents:
        for cid, c in cust.items():
            if c["客户分销层级"] in ("终端医院", "终端药店") and rng.random() < 0.3:
                p = parents[rng.integers(0, len(parents))]
                c["上级供货客户编号"] = p
    df = pd.DataFrame([{k: v for k, v in c.items() if k != "q_c"} for c in cust.values()])
    return df, cust


def _build_price_index(rng, months, mat):
    """每味药材的月度价格因子（含趋势/季节/牛黄冲击）+ 类别级 T24 指数表。"""
    n = len(months)
    shock_idx = months.index(C.GUIXI_SHOCK_MONTH) if C.GUIXI_SHOCK_MONTH in months else None
    factor = {}
    for mid, m in mat.items():
        trend = np.linspace(1.0, 1.0 + rng.uniform(0.02, 0.15), n)   # 缓慢上行
        season = np.array([1.0 - (0.05 if (int(months[t][5:7]) in (8, 9, 10)) else 0.0)
                           for t in range(n)])                       # 产新期回落
        noise = rng.normal(1.0, 0.03, n)
        f = trend * season * noise
        if m["中药材名称"] == C.GUIXI_SHOCK_MATERIAL and shock_idx is not None:
            f[shock_idx:] *= C.GUIXI_SHOCK_MULT
        factor[mid] = np.maximum(0.5, f)

    # T24：按药材类别聚合 + 牛黄单列
    rows = []
    cates = sorted(set(m["药材类别"] for m in mat.values()))
    series_keys = cates + [C.GUIXI_SHOCK_MATERIAL]
    prev_year = {}
    base_level = {k: 100.0 for k in series_keys}
    hist = {k: [] for k in series_keys}
    for t, mon in enumerate(months):
        for key in series_keys:
            if key == C.GUIXI_SHOCK_MATERIAL:
                ids = [mid for mid, m in mat.items() if m["中药材名称"] == key]
            else:
                ids = [mid for mid, m in mat.items() if m["药材类别"] == key]
            if not ids:
                continue
            idx_val = base_level[key] * float(np.mean([factor[i][t] for i in ids]))
            hist[key].append(idx_val)
            mom = (idx_val / hist[key][-2] - 1) if len(hist[key]) >= 2 else 0.0
            yoy = (idx_val / hist[key][-13] - 1) if len(hist[key]) >= 13 else np.nan
            event = ""
            if key == C.GUIXI_SHOCK_MATERIAL and mon == C.GUIXI_SHOCK_MONTH:
                event = "牛黄价格暴涨"
            rows.append({
                "月份": mon, "药材类别": key, "价格指数": round(idx_val, 2),
                "环比涨跌幅": round(mom, 4),
                "同比涨跌幅": (round(yoy, 4) if not np.isnan(yoy) else ""),
                "价格事件标记": event,
            })
    return pd.DataFrame(rows), factor


def build_master(rng) -> Master:
    months, mfirst, mlast = _build_months()
    df_cal = _build_calendar(months, mfirst, mlast)
    salespersons = _build_salespersons()
    df_sup, sup = _build_suppliers(rng)
    df_mat, mat = _build_materials(rng, sup)
    df_prod, prod, bom = _build_products(rng, mat)
    df_bom = _build_bom_df(bom, mat)
    df_cust, cust = _build_customers(rng, salespersons)
    df_idx, factor = _build_price_index(rng, months, mat)
    # 主营药材类别回填（取该供应商所供药材的主类别）
    sup_cate = {}
    for mid, m in mat.items():
        for s in m["suppliers"]:
            sup_cate.setdefault(s, []).append(m["药材类别"])
    for s, rec in sup.items():
        cs = sup_cate.get(s)
        # sorted 保证计数并列时 tie-break 确定（set 迭代序受 PYTHONHASHSEED 影响→不可复现）
        rec["主营药材类别"] = (max(sorted(set(cs)), key=cs.count) if cs else "根茎类")
    df_sup["主营药材类别"] = df_sup["供应商编号"].map(lambda s: sup[s]["主营药材类别"])
    df_sup["是否独家稀缺供应"] = df_sup["供应商编号"].map(lambda s: sup[s]["是否独家稀缺供应"])

    return Master(
        months=months, month_first=mfirst, month_last=mlast, df_calendar=df_cal,
        df_customer=df_cust, df_supplier=df_sup, df_material=df_mat,
        df_product=df_prod, df_bom=df_bom, df_price_index=df_idx,
        cust=cust, sup=sup, mat=mat, prod=prod, bom=bom,
        mat_price_factor=factor, salespersons=salespersons,
    )
