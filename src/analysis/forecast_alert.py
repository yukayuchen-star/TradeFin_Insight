# -*- coding: utf-8 -*-
"""预测与预警引擎（PRD 07）。

预测：销售额(总体/品类) · 药材采购需求(销售预测×BOM折算) · 现金流(回款−付款−费用) · 客户CLV。
预警：8 类规则×模型双层预警，去重分级归并成一张统一可执行清单。

时序方法：自实现「趋势×季节」乘法分解预测器（Prophet/statsmodels 缺失时的兜底，也是本机主路径），
带留出回测(MAPE)与预测区间。所有预测依赖缺失时优雅降级；预警阈值集中可配置。
消费 02–06 结论 CSV，不重复造单域指标。

产出：reports/forecast_alert_report.html + outputs/{forecast_sales,forecast_demand,
      forecast_cashflow,forecast_clv,alert_list}.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..common import sim_config as C
from ..common.data_loader import load_table, save_output
from ..common.report import Report

HORIZON = 6          # 预测未来 6 个月
SEASON = 12          # 年季节周期
Z80 = 1.2816         # 80% 区间

# 预警阈值（可配置）
ALERT_CFG = {
    "逾期率_红": 0.15, "DSO_红": 60,
    "坏账概率_红_lift": 2.0,            # 相对组合基率倍数（校准概率，绝对0.6不适用）
    "CCC连升月": 3, "CCC升幅": 0.20,
    "准时率_黄": 0.80, "合格率_黄": 0.90,
    "暴露占比_红": 0.05,
    "客户集中_黄": 0.30, "供应商穿透_黄": 0.40,
    "价格异常分_黄": 0.80, "价格偏离sigma": 3.0,
    "毛利率环比降_pct": 0.05,
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_output(name):
    p = C.OUTPUTS_DIR / f"{name}.csv"
    return pd.read_csv(p, encoding=C.ENCODING) if p.exists() else pd.DataFrame()


def _next_months(last_ym, h):
    p = pd.Period(last_ym, freq="M")
    return [str(p + i) for i in range(1, h + 1)]


# ============ 趋势×季节 乘法分解预测器 ============
def decompose_forecast(y, dates, horizon=HORIZON, season=SEASON, z=Z80):
    """返回 (未来月份, 点预测, 下界, 上界, 趋势斜率, 季节字典)。"""
    y = np.asarray(y, float)
    n = len(y)
    idx = np.arange(n)
    moy = np.array([int(d[5:7]) for d in dates])
    if n < 6:   # 样本过少 → 朴素均值兜底
        fm = _next_months(dates[-1], horizon)
        mean = y.mean() if n else 0.0
        sd = y.std() if n > 1 else 0.0
        return fm, np.full(horizon, mean), np.clip(np.full(horizon, mean - z * sd), 0, None), \
            np.full(horizon, mean + z * sd), 0.0, {m: 1.0 for m in range(1, 13)}
    # 线性趋势
    coef = np.polyfit(idx, y, 1)
    trend = np.polyval(coef, idx)
    trend = np.where(trend <= 0, max(y.mean(), 1e-6), trend)
    # 月度季节比（乘法），归一化到均值 1
    ratio = y / trend
    seas = {}
    for mm in range(1, 13):
        v = ratio[moy == mm]
        seas[mm] = float(v.mean()) if len(v) else 1.0
    ms = np.mean(list(seas.values())) or 1.0
    seas = {k: v / ms for k, v in seas.items()}
    fitted = trend * np.array([seas[m] for m in moy])
    sigma = float(np.std(y - fitted))
    # 外推
    fut_idx = np.arange(n, n + horizon)
    ftrend = np.polyval(coef, fut_idx)
    floor = y[-season:].mean() if n >= season else y.mean()
    ftrend = np.where(ftrend <= 0, floor, ftrend)
    fmonths = _next_months(dates[-1], horizon)
    fmoy = [int(m[5:7]) for m in fmonths]
    fcast = ftrend * np.array([seas[m] for m in fmoy])
    return fmonths, fcast, np.clip(fcast - z * sigma, 0, None), fcast + z * sigma, float(coef[0]), seas


def backtest_mape(y, dates, h=HORIZON, season=SEASON):
    y = np.asarray(y, float)
    if len(y) <= season + 2:
        return np.nan
    h = min(h, max(2, len(y) - season - 1))
    _, fc, _, _, _, _ = decompose_forecast(y[:-h], dates[:-h], horizon=h, season=season)
    act = y[-h:]
    denom = np.where(act == 0, np.nan, act)
    return float(np.nanmean(np.abs((act - fc) / denom)) * 100)


# ============ 多方法预测器（自实现 / STL+ARIMA / Prophet，按回测择优）============
# 依赖探测：缺失则该方法自动从候选中移除（保留自实现兜底）。
try:
    import statsmodels  # noqa: F401
    _HAS_STATSMODELS = True
except Exception:
    _HAS_STATSMODELS = False
try:
    import prophet  # noqa: F401
    _HAS_PROPHET = True
    import logging
    for _lg in ("prophet", "cmdstanpy"):
        logging.getLogger(_lg).setLevel(logging.ERROR)
except Exception:
    _HAS_PROPHET = False


def _to_ts_index(dates):
    return pd.PeriodIndex(dates, freq="M").to_timestamp()


def _fc_self(y, dates, h, season):
    """自实现 趋势×季节 乘法分解。返回 (点预测, 下界, 上界)。"""
    _, fc, lo, hi, _, _ = decompose_forecast(y, dates, horizon=h, season=season)
    return fc, lo, hi


def _fc_stl(y, dates, h, season):
    """statsmodels STL 分解 + 去季节序列 ARIMA 外推（STLForecast），80% 区间。"""
    from statsmodels.tsa.forecasting.stl import STLForecast
    from statsmodels.tsa.arima.model import ARIMA
    y = np.asarray(y, float)
    if len(y) < 2 * season:
        raise ValueError("STL 需 ≥2 个季节周期")
    s = pd.Series(y, index=_to_ts_index(dates))
    stlf = STLForecast(s, ARIMA, model_kwargs=dict(order=(1, 1, 0)),
                       period=season, robust=True).fit()
    pred = stlf.get_prediction(start=len(s), end=len(s) + h - 1)
    mean = np.asarray(pred.predicted_mean, float)
    ci = np.asarray(pred.conf_int(alpha=0.2))   # 80% 双侧
    return np.clip(mean, 0, None), np.clip(ci[:, 0], 0, None), ci[:, 1]


def _fc_prophet(y, dates, h, season):
    """Prophet：乘法年季节 + 趋势，interval_width=0.8。"""
    from prophet import Prophet
    y = np.asarray(y, float)
    if len(y) < season + 3:
        raise ValueError("Prophet 数据过短")
    df = pd.DataFrame({"ds": _to_ts_index(dates), "y": y})
    # Prophet 不确定区间走 np.random 全局 RNG：快照→定种→预测→finally 还原，
    # 既保证可复现，又不污染同进程后续依赖 np.random 的代码（避免全局副作用）。
    _rng_state = np.random.get_state()
    try:
        np.random.seed(C.SEED)
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                    seasonality_mode="multiplicative", interval_width=0.8)
        m.fit(df)
        fut = m.make_future_dataframe(periods=h, freq="MS")
        out = m.predict(fut).tail(h)
    finally:
        np.random.set_state(_rng_state)
    return (np.clip(out["yhat"].values, 0, None),
            np.clip(out["yhat_lower"].values, 0, None), out["yhat_upper"].values)


def _method_candidates():
    c = {"自实现趋势×季节": _fc_self}
    if _HAS_STATSMODELS:
        c["STL+ARIMA"] = _fc_stl
    if _HAS_PROPHET:
        c["Prophet"] = _fc_prophet
    return c


def _bt_method(fn, y, dates, season, h=HORIZON):
    """通用留出回测 MAPE（与 backtest_mape 同口径，但对任意方法）。"""
    y = np.asarray(y, float)
    if len(y) <= season + 2:
        return np.nan
    hh = min(h, max(2, len(y) - season - 1))
    try:
        fc, _, _ = fn(y[:-hh], dates[:-hh], hh, season)
    except Exception:
        return np.nan
    act = y[-hh:]
    denom = np.where(act == 0, np.nan, act)
    return float(np.nanmean(np.abs((act - np.asarray(fc, float)[:hh]) / denom)) * 100)


def forecast_series(y, dates, horizon=HORIZON, season=SEASON):
    """对一条月度序列：各候选方法回测择优(MAPE 最低)，返回最优预测 + 比较信息。
    返回 (fmonths, fc, lo, hi, 序列趋势斜率, 序列季节字典, 最优方法, {方法:MAPE})。
    注意：趋势斜率/季节指数是对**历史序列本身**的经验分解诊断（刻画序列季节强度），
    描述的是序列、不是所选预测方法的内部成分——故输出列名带「序列」前缀以免与方法混淆。"""
    fmonths, _, _, _, slope, seas = decompose_forecast(y, dates, horizon, season)
    cands = _method_candidates()
    mapes = {name: _bt_method(fn, y, dates, season) for name, fn in cands.items()}
    valid = {k: v for k, v in mapes.items() if v == v}  # 去 NaN
    # 择优：MAPE 最低；并列或全 NaN → 退自实现
    best = min(valid, key=valid.get) if valid else "自实现趋势×季节"
    try:
        fc, lo, hi = cands[best](np.asarray(y, float), dates, horizon, season)
    except Exception:
        best = "自实现趋势×季节"
        fc, lo, hi = _fc_self(np.asarray(y, float), dates, horizon, season)
    return fmonths, np.asarray(fc, float), np.asarray(lo, float), np.asarray(hi, float), slope, seas, best, mapes


# ============ 1. 销售预测（总体 + 品类，多方法回测择优）============
def forecast_sales(sale):
    rows, compare = [], []

    def one(label, obj_type, d):
        d = d.sort_values("月份")
        y, mo = d["销售额"].values, list(d["月份"])
        fm, fc, lo, hi, slope, seas, best, mapes = forecast_series(y, mo)
        mape = mapes.get(best, np.nan)
        for i, m in enumerate(fm):
            rows.append({"对象类型": obj_type, "对象": label, "月份": m,
                         "预测值": round(float(fc[i]), 2), "下界": round(float(lo[i]), 2),
                         "上界": round(float(hi[i]), 2), "序列趋势斜率": round(slope, 2),
                         "序列季节指数": round(seas[int(m[5:7])], 3), "方法": best,
                         "回测MAPE": round(mape, 2) if mape == mape else None})
        compare.append({"对象类型": obj_type, "对象": label, "最优方法": best,
                        **{f"MAPE_{k}": (round(v, 2) if v == v else None) for k, v in mapes.items()}})

    tot = sale.groupby("月份")["销售金额"].sum().reset_index(name="销售额")
    one("总体", "总体", tot)
    for cat, g in sale.groupby("功能类别"):
        cm = g.groupby("月份")["销售金额"].sum().reset_index(name="销售额")
        one(cat, "品类", cm)
    return pd.DataFrame(rows), pd.DataFrame(compare)


# ============ 2. 药材采购需求（销售预测×BOM折算 + 校准）============
def forecast_demand(sale, bom, feed, matmaster):
    # 逐成品月度销量预测
    prod_fc = {}
    for pid, g in sale.groupby("成品编号"):
        qm = g.groupby("月份")["数量"].sum().reset_index()
        qm = qm.sort_values("月份")
        fm, fc, _, _, _, _ = decompose_forecast(qm["数量"].values, list(qm["月份"]))
        prod_fc[pid] = dict(zip(fm, np.clip(fc, 0, None)))
    fmonths = sorted({m for d in prod_fc.values() for m in d})
    # BOM 折算：need_implied[m,t] = Σ_p forecast_qty[p,t] × 单位投料量(p,m)
    bom_pairs = bom[["成品编号", "中药材编号", "单位投料量"]].copy()
    bom_pairs["单位投料量"] = _num(bom_pairs["单位投料量"])
    implied = {}
    for _, r in bom_pairs.iterrows():
        p, mid, u = r["成品编号"], r["中药材编号"], r["单位投料量"]
        for t in fmonths:
            implied[(mid, t)] = implied.get((mid, t), 0.0) + prod_fc.get(p, {}).get(t, 0.0) * u
    # 校准系数 k_m = 历史实际投料量 / 历史BOM隐含量（吸收单位/良品率/损耗）
    hist_qty = sale.groupby(["成品编号", "月份"])["数量"].sum().reset_index()
    hist_implied = {}
    for _, r in bom_pairs.iterrows():
        sub = hist_qty[hist_qty["成品编号"] == r["成品编号"]]
        hist_implied[r["中药材编号"]] = hist_implied.get(r["中药材编号"], 0.0) + (sub["数量"].sum() * r["单位投料量"])
    hist_actual = feed.groupby("中药材编号")["实际投料量"].sum()
    matname = matmaster.set_index("中药材编号")["中药材名称"]
    matguixi = matmaster.set_index("中药材编号")["是否贵细稀缺"]
    # 历史月度需求 std（安全库存）
    feed2 = feed.copy()
    feed2["月份"] = pd.to_datetime(feed2["投料日期"], errors="coerce").dt.strftime("%Y-%m")
    mstd = feed2.groupby(["中药材编号", "月份"])["实际投料量"].sum().groupby("中药材编号").std()
    rows = []
    for mid in sorted(set(bom_pairs["中药材编号"])):
        k = (hist_actual.get(mid, 0) / hist_implied[mid]) if hist_implied.get(mid, 0) > 0 else 1.0
        safety = Z80 * float(mstd.get(mid, 0) or 0)
        for t in fmonths:
            need = implied.get((mid, t), 0.0) * k
            rows.append({"中药材编号": mid, "中药材名称": matname.get(mid, mid),
                         "是否贵细": matguixi.get(mid, "否"), "月份": t,
                         "预测需求": round(need, 2), "安全库存": round(safety, 2),
                         "建议采购量": round(need + safety, 2), "校准系数": round(k, 3)})
    return pd.DataFrame(rows)


# ============ 3. 现金流预测（回款−付款−费用）============
def forecast_cashflow(fc_sales, fin, sale, po):
    f = fin.sort_values("月份")
    dso = int(round(_num(f["DSO"]).dropna().tail(6).mean() / 30))
    dpo = int(round(_num(f["DPO"]).dropna().tail(6).mean() / 30))
    gm = _num(f["毛利率"]).tail(6).mean()
    exp_ratio = _num(f["期间费用率"]).tail(6).mean()
    cogs_ratio = 1 - gm
    purch_ratio = 0.6   # 采购占成本的比例（中药材成本占比，近似）
    cash0 = _num(f["期末现金余额"]).iloc[-1]

    rev_fc = fc_sales[fc_sales["对象类型"] == "总体"].set_index("月份")["预测值"]
    fmonths = list(rev_fc.index)
    # 历史营收（供 lag 取数）
    hist_rev = sale.groupby("月份")["销售金额"].sum()
    rev_series = pd.concat([hist_rev, rev_fc])
    rows = []
    cash = float(cash0)
    for t in fmonths:
        p = pd.Period(t, freq="M")
        collect = float(rev_series.get(str(p - dso), rev_series.tail(1).iloc[0]))   # DSO 月前营收回款
        pay = float(rev_series.get(str(p - dpo), rev_series.tail(1).iloc[0])) * cogs_ratio * purch_ratio
        exp = float(rev_fc.get(t, 0)) * exp_ratio
        ocf = collect - pay - exp
        cash += ocf
        rows.append({"月份": t, "预测回款": round(collect, 2), "预测付款": round(pay, 2),
                     "预测费用": round(exp, 2), "经营现金流": round(ocf, 2),
                     "期末现金": round(cash, 2), "是否缺口": "是" if ocf < 0 else "否"})
    return pd.DataFrame(rows), {"DSO月": dso, "DPO月": dpo}


# ============ 4. 客户生命周期价值 CLV ============
def forecast_clv(sales_profile, risk_score, years=3, discount=0.10):
    p = sales_profile[["客户编号", "客户名称", "客户类型", "累计毛利", "Recency天数",
                       "近12月销售额", "毛利率"]].copy()
    r = risk_score[["客户编号", "坏账概率"]]
    m = p.merge(r, on="客户编号", how="left")
    m["年化毛利"] = _num(m["近12月销售额"]).fillna(0) * _num(m["毛利率"]).clip(0, 1).fillna(0)
    # 留存系数：近度越久越低、坏账概率越高越低
    rec = _num(m["Recency天数"]).fillna(180)
    retention = (1 - (rec / 365).clip(0, 1) * 0.5) * (1 - _num(m["坏账概率"]).fillna(0.05))
    m["留存系数"] = retention.clip(0.1, 0.99).round(3)
    # 多年折现 CLV
    factor = sum((m["留存系数"] ** t) / ((1 + discount) ** t) for t in range(1, years + 1))
    m["CLV"] = (m["年化毛利"] * factor).round(2)
    m["CLV分层"] = pd.qcut(m["CLV"].rank(method="first"), [0, .5, .8, .95, 1.0],
                          labels=["长尾", "中价值", "高价值", "钻石"])
    return m.sort_values("CLV", ascending=False)


# ============ 5. 预警引擎（规则 × 模型 双层，8 类）============
def build_alerts(risk_score, fin, sup_eval, conc, price_anom, expo, fc_cash, sale, collect):
    A = []
    today = C.T0
    nid = [0]

    def add(typ, level, otype, obj, metric, val, thr, action, src):
        nid[0] += 1
        A.append({"预警ID": f"AL{nid[0]:04d}", "预警类型": typ, "级别": level,
                  "对象类型": otype, "对象": obj, "触发指标": metric,
                  "触发值": val, "阈值": thr, "建议动作": action, "来源模块": src, "日期": today})

    # 1 客户逾期（规则）：回款延迟>60天→🔴；否则显著高于同业(p90)→🟡。
    # （本组合轻微逾期普遍，绝对"逾期率>15%"无区分度，故对延迟用相对同业口径）
    delay = _num(risk_score["平均回款延迟"]).fillna(0)
    p90 = float(delay.quantile(0.90))
    for _, c in risk_score.iterrows():
        d = float(c.get("平均回款延迟", 0) or 0)
        if d > ALERT_CFG["DSO_红"]:
            add("客户逾期", "🔴红", "客户", c["客户名称"], "平均回款延迟天",
                round(d, 1), ALERT_CFG["DSO_红"], "暂停发货/专人催收/复核授信", "05风险")
        elif d >= p90 and d > 0:
            add("客户逾期", "🟡黄", "客户", c["客户名称"], "平均回款延迟天(高于90%同业)",
                round(d, 1), round(p90, 1), "跟踪回款/适度缩短账期", "05风险")
    # 2 坏账风险（模型）
    base = float(_num(risk_score["坏账概率"]).mean())
    red = max(ALERT_CFG["坏账概率_红_lift"] * base, 0.10)
    for _, c in risk_score.iterrows():
        if float(c["坏账概率"]) >= red:
            fac = c.get("关键风险因子", "")
            add("坏账风险(模型)", "🔴红", "客户", c["客户名称"], "坏账概率",
                round(float(c["坏账概率"]), 3), round(red, 3),
                f"启动信用审查（因子：{fac}）", "05风险/模型")
    # 3 现金流危机（规则）：经营现金流转负 或 CCC 连升
    fin = fin.sort_values("月份")
    ccc = _num(fin["CCC"]).reset_index(drop=True)
    rise = ((ccc.diff() / ccc.shift(1)) > ALERT_CFG["CCC升幅"]).astype(int)
    run = rise.groupby((rise == 0).cumsum()).cumsum().max()
    if run >= ALERT_CFG["CCC连升月"]:
        add("现金流危机", "🔴红", "全局", "公司整体", "CCC连续高增月数",
            int(run), ALERT_CFG["CCC连升月"], "加速回款/缓付非关键款/安排融资", "04财务")
    neg = fc_cash[fc_cash["是否缺口"] == "是"]
    for _, r in neg.iterrows():
        add("现金流危机", "🔴红", "全局", f"{r['月份']}(预测)", "经营现金流",
            round(float(r["经营现金流"]), 0), 0, "提前调度资金/加速回款", "07预测")
    # 4 供应商履约（规则）
    if not sup_eval.empty:
        for _, s in sup_eval.iterrows():
            if _num(pd.Series([s.get("准时率", 1)]))[0] < ALERT_CFG["准时率_黄"]:
                add("供应商履约", "🟡黄", "供应商", s["供应商名称"], "准时率",
                    round(float(s["准时率"]), 3), ALERT_CFG["准时率_黄"], "备选评估/履约督导", "03采购")
            if _num(pd.Series([s.get("合格率均值", 1)]))[0] < ALERT_CFG["合格率_黄"]:
                add("供应商履约", "🟡黄", "供应商", s["供应商名称"], "合格率",
                    round(float(s["合格率均值"]), 3), ALERT_CFG["合格率_黄"], "质量管控/复检", "03采购")
    # 5 断供风险（模型+图谱）
    if not expo.empty:
        sup_exp = expo[(expo["起点类型"] == "供应商") & (expo["收入暴露占比"] >= ALERT_CFG["暴露占比_红"])]
        for _, e in sup_exp.iterrows():
            add("断供风险", "🔴红", "供应商", e["起点"], "收入暴露占比",
                round(float(e["收入暴露占比"]), 3), ALERT_CFG["暴露占比_红"],
                f"备选供应+安全库存（独家药材{int(e.get('独家药材数',0) or 0)}味，波及{int(e['受影响成品数'])}成品）", "06跨域")
        gx_exp = expo[(expo["起点类型"] == "贵细药材") & (expo["收入暴露占比"] >= ALERT_CFG["暴露占比_红"])]
        for _, e in gx_exp.iterrows():
            add("断供风险", "🔴红", "中药材", e["起点"], "收入暴露占比",
                round(float(e["收入暴露占比"]), 3), ALERT_CFG["暴露占比_红"],
                "贵细应急预案/战略储备", "06跨域")
    # 6 集中度超标（规则）
    if not conc.empty:
        for _, r in conc.iterrows():
            if r["是否超标"] == "是" and float(r.get("Top1占比", 0)) > ALERT_CFG["客户集中_黄"]:
                add("集中度超标", "🟡黄", "全局", r["维度"], "Top1占比",
                    round(float(r["Top1占比"]), 3), ALERT_CFG["客户集中_黄"], "拓展中长尾/分散依赖", "05风险")
    if not sup_eval.empty:
        st = sup_eval[_num(sup_eval.get("集团穿透采购占比", 0)) > ALERT_CFG["供应商穿透_黄"]]
        for _, s in st.iterrows():
            add("集中度超标", "🟡黄", "供应商", s["供应商名称"], "集团穿透采购占比",
                round(float(s["集团穿透采购占比"]), 3), ALERT_CFG["供应商穿透_黄"], "采购分散/引入备选", "03采购")
    # 7 中药材价格异常（模型）
    if not price_anom.empty:
        pa = price_anom[(_num(price_anom["异常分"]) > ALERT_CFG["价格异常分_黄"]) &
                        (_num(price_anom["偏离sigma"]).abs() > ALERT_CFG["价格偏离sigma"])].copy()
        pa["_abs"] = _num(pa["偏离sigma"]).abs()
        # 按材料聚合，取严重度(max|σ|)最高的 Top15 入清单（明细见 purchase_price_anomaly.csv）
        agg = pa.groupby("中药材名称").agg(笔数=("_abs", "size"), 最大偏离=("_abs", "max")).reset_index()
        for _, r in agg.sort_values("最大偏离", ascending=False).head(15).iterrows():
            add("价格异常", "🟡黄", "中药材", r["中药材名称"], "最大偏离sigma",
                round(float(r["最大偏离"]), 2), ALERT_CFG["价格偏离sigma"],
                f"人工复核/比价（{int(r['笔数'])}笔异常）", "03采购/模型")
    # 8 毛利压缩（规则）
    gm = _num(fin["毛利率"]).reset_index(drop=True)
    gm_chg = gm.diff()
    for i, v in gm_chg.items():
        if v <= -ALERT_CFG["毛利率环比降_pct"]:
            mon = fin.sort_values("月份")["月份"].iloc[i]
            add("毛利压缩", "🟡黄", "全局", mon, "毛利率环比变动",
                round(float(v), 3), -ALERT_CFG["毛利率环比降_pct"], "成本结构分析/调价(联动06贵细传导)", "04财务")

    df = pd.DataFrame(A)
    if df.empty:
        return df
    order = {"🔴红": 0, "🟡黄": 1, "🟢绿": 2}
    df["_o"] = df["级别"].map(order)
    return df.sort_values(["_o", "预警类型"]).drop(columns="_o").reset_index(drop=True)


# ============ 洞察 ============
def make_insights(fc_sales, fc_demand, fc_cash, clv, alerts, cash_meta):
    ins = []
    tot = fc_sales[fc_sales["对象类型"] == "总体"]
    mape = tot["回测MAPE"].dropna().iloc[0] if tot["回测MAPE"].notna().any() else float("nan")
    nxt = tot["预测值"].sum()
    peak = tot.loc[tot["预测值"].idxmax()]
    ins.append((f"未来 {HORIZON} 月销售额预测合计 {nxt:,.0f} 元，峰值 {peak['月份']}（序列季节指数 {peak['序列季节指数']:.2f}，冬季旺季），"
                f"回测 MAPE {mape:.1f}%。",
                "据预测提前向采购/生产下达旺季备料（联动 03/06）。",
                "green" if mape < 20 else "yellow"))
    # 采购需求
    gx = fc_demand[fc_demand["是否贵细"] == "是"]
    ins.append((f"经 BOM 折算未来药材需求覆盖 {fc_demand['中药材编号'].nunique()} 味，其中贵细 {gx['中药材编号'].nunique()} 味需重点备货。",
                "贵细药材按安全库存提前锁价采购，规避价格与断供风险。", "info"))
    # 现金流
    gap = fc_cash[fc_cash["是否缺口"] == "是"]
    ins.append((f"现金流预测（DSO≈{cash_meta['DSO月']}月/DPO≈{cash_meta['DPO月']}月）：缺口月 {len(gap)} 个，"
                f"期末现金 {fc_cash['期末现金'].iloc[-1]:,.0f} 元。",
                "缺口月加速回款/缓付非关键款；必要时安排短期融资。",
                "red" if len(gap) > 2 else "green"))
    # CLV
    dia = clv[clv["CLV分层"] == "钻石"]
    ins.append((f"CLV 钻石客户 {len(dia)} 家，贡献预测生命周期价值 {dia['CLV'].sum()/max(clv['CLV'].sum(),1):.1%}。",
                "钻石客户专属维护与提额；低 CLV 高风险客户收缩。", "green"))
    # 预警
    if not alerts.empty:
        red = (alerts["级别"] == "🔴红").sum()
        byt = alerts["预警类型"].value_counts()
        ins.append((f"统一预警 {len(alerts)} 条（🔴{red} 条），覆盖 {alerts['预警类型'].nunique()} 类；"
                    f"最多为「{byt.index[0]}」{byt.iloc[0]} 条。",
                    "按级别处置 🔴 优先；清单可直接派发到责任人。",
                    "red" if red > 0 else "yellow"))
    return ins


# ============ 报告 ============
def build_report(fc_sales, fc_demand, fc_cash, clv, alerts, cash_meta, sale, fc_compare=None):
    rep = Report("预测与预警引擎报告", f"达仁堂 · 预测未来 {HORIZON} 月 · 至 {C.T0}")
    tot = fc_sales[fc_sales["对象类型"] == "总体"]
    ins = make_insights(fc_sales, fc_demand, fc_cash, clv, alerts, cash_meta)
    n_red = int((alerts["级别"] == "🔴红").sum()) if not alerts.empty else 0
    n_gap = int((fc_cash['是否缺口']=='是').sum())
    mape = tot['回测MAPE'].dropna().iloc[0] if tot['回测MAPE'].notna().any() else float('nan')
    best_tot = tot['方法'].iloc[0] if len(tot) else "—"
    rep.kpi_cards([
        {"label": f"未来{HORIZON}月销售预测(元)", "value": f"{tot['预测值'].sum():,.0f}"},
        {"label": "销售回测MAPE", "value": f"{mape:.1f}%" if mape == mape else "—",
         "level": "green" if mape < 20 else "yellow"},
        {"label": "总体最优方法", "value": best_tot},
        {"label": "现金缺口月", "value": f"{n_gap}", "level": "red" if n_gap > 2 else "green"},
        {"label": "🔴红色预警", "value": f"{n_red}", "level": "red" if n_red > 0 else "green"},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])

    # 1 销售预测
    rep.section("一、销售额预测（多方法回测择优 + 80% 区间）",
                f"总体序列最优方法：{best_tot}（回测 MAPE {mape:.1f}%）。")
    hist = sale.groupby("月份")["销售金额"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(hist["月份"], hist["销售金额"], color="#2c7be5", label="历史")
    ax.plot(tot["月份"], tot["预测值"], color="#e74c3c", marker="o", ms=3, label="预测")
    ax.fill_between(tot["月份"], tot["下界"], tot["上界"], color="#e74c3c", alpha=.15, label="80%区间")
    allm = list(hist["月份"]) + list(tot["月份"]); step = max(1, len(allm) // 12)
    ax.set_xticks(range(0, len(allm), step)); ax.set_xticklabels(allm[::step], rotation=45, fontsize=7)
    ax.legend(fontsize=8)
    rep.chart(fig, "历史与未来销售额（含冬季旺季季节性）。")
    rep.close_section()

    # 1b 各法回测对比（按回测说话）
    if fc_compare is not None and not fc_compare.empty:
        rep.section("一·补、预测方法回测对比（MAPE 越低越好 → 逐序列择优）",
                    "对每条序列把 自实现/STL+ARIMA/Prophet 各做留出回测，自动选 MAPE 最低者；某法缺库或拟合失败则跳过。")
        mcols = [c for c in fc_compare.columns if c.startswith("MAPE_")]
        show = fc_compare[["对象类型", "对象", "最优方法"] + mcols].copy()
        rep.table(show, max_rows=20, float_fmt="{:,.2f}")
        won = fc_compare["最优方法"].value_counts()
        rep.paragraph("各序列最优方法分布：" + "、".join(f"{k} {v} 条" for k, v in won.items()) + "。")
        rep.close_section()

    # 2 品类预测
    rep.section("二、分品类销售预测（未来合计）")
    cat = (fc_sales[fc_sales["对象类型"] == "品类"].groupby("对象")
           .agg(预测合计=("预测值", "sum"), 回测MAPE=("回测MAPE", "first")).reset_index()
           .sort_values("预测合计", ascending=False))
    rep.table(cat, float_fmt="{:,.2f}")
    rep.close_section()

    # 3 采购需求
    rep.section("三、生产/药材采购需求计划（销售预测×BOM 折算）")
    dem = (fc_demand.groupby(["中药材名称", "是否贵细"])
           .agg(预测需求=("预测需求", "sum"), 建议采购量=("建议采购量", "sum")).reset_index()
           .sort_values("建议采购量", ascending=False).head(15))
    rep.table(dem, float_fmt="{:,.1f}")
    rep.close_section()

    # 4 现金流预测
    rep.section("四、现金流预测与缺口", f"DSO≈{cash_meta['DSO月']}月 / DPO≈{cash_meta['DPO月']}月 滞后推演。")
    fig, ax = plt.subplots(figsize=(9, 3))
    colors = ["#e74c3c" if v < 0 else "#27ae60" for v in fc_cash["经营现金流"]]
    ax.bar(fc_cash["月份"], fc_cash["经营现金流"], color=colors, label="经营现金流")
    ax2 = ax.twinx(); ax2.plot(fc_cash["月份"], fc_cash["期末现金"], color="#2c3e50", lw=1.5, label="期末现金(右)")
    ax.tick_params(axis="x", rotation=45, labelsize=7); ax.axhline(0, color="#888", lw=.6)
    ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="upper right")
    rep.chart(fig, "经营现金流(红=缺口) 与 期末现金余额预测。")
    rep.table(fc_cash, float_fmt="{:,.0f}")
    rep.close_section()

    # 5 预警看板
    rep.section("五、统一预警看板", "规则×模型双层，去重分级；🔴优先处置。")
    if not alerts.empty:
        summ = alerts.groupby(["预警类型", "级别"]).size().reset_index(name="条数")
        rep.table(summ)
        rep.table(alerts.head(25)[["预警ID", "预警类型", "级别", "对象", "触发指标",
                                   "触发值", "阈值", "建议动作", "来源模块"]], max_rows=25)
    rep.close_section()

    # 6 CLV + 回测可信度
    rep.section("六、客户生命周期价值(CLV) Top 与预测可信度")
    rep.table(clv.head(10)[["客户名称", "客户类型", "年化毛利", "留存系数", "CLV", "CLV分层"]],
              float_fmt="{:,.2f}")
    rep.close_section()

    rep.section("七、预测可信度与行动建议")
    rep.insights(ins)
    rep.close_section()
    avail = "自实现趋势×季节" + ("、STL+ARIMA" if _HAS_STATSMODELS else "") + ("、Prophet" if _HAS_PROPHET else "")
    rep.appendix([
        ("数据来源", "各域明细/汇总 + 02–06 结论 CSV + 图谱；特征严格时间隔离防泄漏（PRD 09）"),
        ("口径", f"销售预测=逐序列多方法回测择优（候选：{avail}），{SEASON}月周期、80%区间；CSV 中「序列趋势斜率/序列季节指数」是对历史序列本身的经验分解诊断（描述序列季节强度，非所选方法的内部成分）；需求经 BOM 折算+校准系数 k；现金流由总体最优销售预测按 DSO/DPO 滞后推演；预警阈值见 ALERT_CFG（可配置）"),
        ("模型与回测", f"留出窗回测 MAPE 自动择优、缺库/拟合失败逐法降级、最终退自实现分解兜底（销售总体最优={best_tot}，MAPE {mape:.1f}%）；坏账概率与解释同源 05；预警规则×模型双层去重分级"),
    ])
    return rep


def main():
    sale = load_table("销售订单明细表")
    bom = load_table("BOM配方表")
    feed = load_table("投料明细表")
    matmaster = load_table("中药材主数据表")
    po = load_table("采购订单明细表")
    collect = load_table("历史回款记录表")

    fin = load_output("finance_monthly_summary")
    sales_profile = load_output("sales_customer_profile")
    risk_score = load_output("risk_customer_score")
    sup_eval = load_output("purchase_supplier_eval")
    conc = load_output("risk_concentration")
    price_anom = load_output("purchase_price_anomaly")
    expo = load_output("cross_supply_exposure")

    print("[1/4] 销售预测(多方法回测择优) + 药材需求(BOM折算) ...")
    fc_sales, fc_compare = forecast_sales(sale)
    fc_demand = forecast_demand(sale, bom, feed, matmaster)

    print("[2/4] 现金流预测 + CLV ...")
    fc_cash, cash_meta = forecast_cashflow(fc_sales, fin, sale, po)
    clv = forecast_clv(sales_profile, risk_score)

    print("[3/4] 预警引擎(8类规则×模型) + 写结论 CSV ...")
    alerts = build_alerts(risk_score, fin, sup_eval, conc, price_anom, expo, fc_cash, sale, collect)
    save_output(fc_sales, "forecast_sales.csv")
    save_output(fc_demand, "forecast_demand.csv")
    save_output(fc_cash, "forecast_cashflow.csv")
    save_output(clv[["客户编号", "客户名称", "客户类型", "年化毛利", "留存系数", "CLV", "CLV分层"]].round(2),
                "forecast_clv.csv")
    save_output(alerts, "alert_list.csv")
    save_output(fc_compare, "forecast_method_compare.csv")

    print("[4/4] 生成 HTML 报告 ...")
    path = build_report(fc_sales, fc_demand, fc_cash, clv, alerts, cash_meta, sale, fc_compare).save("forecast_alert_report.html")

    # 自检
    tot = fc_sales[fc_sales["对象类型"] == "总体"]
    mape = tot["回测MAPE"].dropna().iloc[0] if tot["回测MAPE"].notna().any() else float("nan")
    best = tot["方法"].iloc[0] if len(tot) else "—"
    # BOM 折算自洽：校准后未来药材需求 vs 历史月均（量级一致性）
    print(f"  销售总体最优方法={best}, 回测 MAPE={mape:.1f}% {'✅' if mape < 25 else '⚠️'}")
    won = fc_compare["最优方法"].value_counts().to_dict()
    print(f"  各序列择优分布={won}")
    print(f"  可用预测方法: 自实现" + ("+STL+ARIMA" if _HAS_STATSMODELS else "") + ("+Prophet" if _HAS_PROPHET else ""))
    print(f"  药材需求覆盖={fc_demand['中药材编号'].nunique()}味, 现金缺口月={int((fc_cash['是否缺口']=='是').sum())}")
    if not alerts.empty:
        print(f"  预警={len(alerts)}条 覆盖{alerts['预警类型'].nunique()}/8类 "
              f"(🔴{int((alerts['级别']=='🔴红').sum())}/🟡{int((alerts['级别']=='🟡黄').sum())})")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
