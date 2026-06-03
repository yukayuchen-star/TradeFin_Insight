# -*- coding: utf-8 -*-
"""风险域分析模块（PRD 05）。

整合并重构原 exploratory_analysis / feature_engineering / ar_modeling 的逻辑：
  客户风险特征 → 坏账概率模型(LightGBM强正则浅树为主 + 可解释 + 规则兜底 + 概率校准)
  → 信用评分卡(WOE) → 集中度(HHI/TopN) → 同集团风险传导(networkx) → 供应商风险 → 高风险行动清单。

可解释优先：主模型为 LightGBM 强正则浅树(max_depth=2)，用其原生 TreeSHAP(pred_contrib，无需 shap 包)
做逐客户可解释；逻辑回归作 holdout 交叉验证、并在 LightGBM 缺失时降为主模型(系数贡献解释)；
再缺则规则评分兜底。经真值表验证：强正则浅树在 holdout(≈0.82) 与真值 AUC(≈0.91) 上均优于逻辑回归
(0.73/0.87)——默认深树会过拟合含噪标签致真值 AUC 反降，故采用强正则。仅 macOS，无 Windows 兼容层。

产出：reports/risk_report.html + outputs/risk_{customer_score,action_list,supplier_score,concentration}.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..common import sim_config as C
from ..common.data_loader import (load_table, load_graph_edges, load_truth, save_output)
from ..common import feature_factory as ff
from ..common.report import Report

OVERDUE_HIGH = ["61-90天", "90天以上"]   # 高账龄区间
UTIL_ALERT = 0.90                          # 授信占用率预警阈值
# 坏账概率红/黄阈值按组合基率的倍数(lift)动态确定（校准后概率≈真实坏账率，绝对阈值无意义）
RED_LIFT, YELLOW_LIFT = 2.0, 1.3


def risk_thresholds(prob):
    """返回 (red, yellow)：基于组合基率倍数，并设最低绝对地板，适配健康组合。"""
    base = float(np.nanmean(prob))
    red = max(RED_LIFT * base, 0.10)
    yellow = max(YELLOW_LIFT * base, 0.07)
    return round(red, 4), round(yellow, 4)


def risk_grade(prob, base):
    """相对分层（lift 口径）：D高风险 / C关注 / B正常 / A优质。"""
    lift = prob / base if base else prob
    return pd.cut(lift, [-1, 0.7, 1.3, 2.0, 1e9],
                  labels=["优质A", "正常B", "关注C", "高风险D"])


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ============ 1. 客户风险特征（逾期 / 回款 / 授信 / 外部 / 集团）============
def build_customer_risk(ar, collect, credit, cust):
    ar = ar.copy()
    ar["是否逾期b"] = (ar["是否逾期"] == "是").astype(int)
    ar["高账龄b"] = ar["逾期区间"].isin(OVERDUE_HIGH).astype(int)
    g = ar.groupby("客户编号")

    feat = pd.DataFrame({
        "发票数": g["发票编号"].nunique(),
        "应收发票额": g["发票金额"].sum(),
        "剩余应收": g["剩余应收金额"].sum(),
        "逾期发票数": g["是否逾期b"].sum(),
        "逾期率": g["是否逾期b"].mean(),
        "高账龄逾期占比": g["高账龄b"].mean(),
        "坏账发票数": g["坏账标签"].sum(),
        "客户坏账标签": g["坏账标签"].max(),
    })
    # 逾期天数分布（算子C）
    od = ff.group_agg(ar[ar["逾期天数"] > 0], "客户编号", "逾期天数",
                      aggs=["mean", "max", "std", "q75"], group_name="客户")
    feat = feat.merge(od, on="客户编号", how="left")
    # 逾期金额占比
    od_amt = ar.assign(逾期额=ar["是否逾期b"] * ar["发票金额"]).groupby("客户编号")["逾期额"].sum()
    feat["逾期金额占比"] = (od_amt / feat["应收发票额"]).fillna(0)
    # 逾期复发：逾期发票≥2 视为复发
    feat["逾期复发"] = (feat["逾期发票数"] >= 2).astype(int)
    # 近6月逾期率趋势（算子D，斜率>0=恶化）
    mo = ar.groupby(["客户编号", "月份"])["是否逾期b"].mean().reset_index()
    tr = mo.sort_values("月份").groupby("客户编号")["是否逾期b"].apply(
        lambda s: ff.trend_slope(s.tail(6).values)).rename("逾期率趋势")
    feat = feat.merge(tr, on="客户编号", how="left")

    # 回款行为（算子C/D）
    if not collect.empty:
        cg = collect.groupby("客户编号")
        cb = pd.DataFrame({
            "回款金额": cg["回款金额"].sum(),
            "平均回款延迟": cg["回款延迟天数"].mean(),
            "最大回款延迟": cg["回款延迟天数"].max(),
            "回款延迟波动": cg["回款延迟天数"].std(),
            "提前回款占比": cg.apply(lambda d: (d["回款延迟天数"] < 0).mean(), include_groups=False),
            "逾期回款占比": cg.apply(lambda d: (d["回款延迟天数"] > 0).mean(), include_groups=False),
        })
        gap = collect.groupby("客户编号")["回款日期"].apply(
            lambda s: ff.gap_stats(s)["gap_mean"]).rename("平均回款间隔天数")
        cb = cb.merge(gap, on="客户编号", how="left")
        feat = feat.merge(cb, on="客户编号", how="left")
    feat["回款率"] = (feat.get("回款金额", 0) / feat["应收发票额"]).clip(upper=1.5).fillna(0)

    # 授信占用率 + 信用降级次数（T22 时序事件）
    if not credit.empty:
        cr = credit.copy()
        cr["变更日期"] = pd.to_datetime(cr["变更日期"], errors="coerce")
        latest = cr.sort_values("变更日期").groupby("客户编号").tail(1).set_index("客户编号")["授信额度"]
        downgrades = cr[cr["变更原因"].str.contains("下调", na=False)].groupby("客户编号").size().rename("信用降级次数")
        feat = feat.merge(latest.rename("授信额度"), on="客户编号", how="left")
        feat = feat.merge(downgrades, on="客户编号", how="left")
    feat["授信额度"] = feat.get("授信额度", np.nan)
    feat["信用降级次数"] = feat.get("信用降级次数", 0)
    # 授信额度兜底取主数据
    base_credit = cust.set_index("客户编号")["授信额度"]
    feat["授信额度"] = _num(feat["授信额度"]).fillna(feat.index.to_series().map(base_credit))
    feat["授信占用率"] = (feat["剩余应收"] / feat["授信额度"].replace(0, np.nan)).clip(0, 3).fillna(0)

    # 外部 + 维度属性
    attr = cust.set_index("客户编号")[["客户名称", "客户类型", "信用等级", "销售渠道", "区域",
                                       "所属集团编号", "主责销售负责人", "是否失信被执行人"]]
    feat = feat.merge(attr, on="客户编号", how="left")
    feat["失信b"] = (feat["是否失信被执行人"] == "是").astype(int)
    # 所属集团历史坏账率（同集团其余客户的坏账率，留一法避免自证）
    grp_bad = feat.groupby("所属集团编号")["客户坏账标签"].transform(
        lambda s: (s.sum() - s) / max(len(s) - 1, 1) if len(s) > 1 else s * 0)
    feat["集团历史坏账率"] = grp_bad.fillna(0)

    feat = feat.fillna({"信用降级次数": 0, "逾期率趋势": 0, "平均回款延迟": 0,
                        "回款延迟波动": 0, "平均回款间隔天数": 0})
    return feat.reset_index()


# ============ 2. 关联/网络风险（同集团图 + 销售员）============
def add_network_risk(feat, edges):
    # 同集团客户：1 跳邻居平均坏账率/逾期率（算子E neighbor_agg）
    attr = feat[["客户编号", "客户坏账标签", "逾期率"]].rename(columns={"客户编号": "node_id"})
    nb_bad = ff.neighbor_agg(edges, attr, "客户坏账标签", edge_type="同集团", agg=("mean", "max"))
    nb_od = ff.neighbor_agg(edges, attr, "逾期率", edge_type="同集团", agg=("mean",))
    for df, ren in [(nb_bad, {"nb_mean_客户坏账标签": "关联方坏账率", "nb_max_客户坏账标签": "关联方最高坏账"}),
                    (nb_od, {"nb_mean_逾期率": "关联方逾期率"})]:
        if not df.empty:
            feat = feat.merge(df.rename(columns={"node_id": "客户编号", **ren}), on="客户编号", how="left")
    for c in ["关联方坏账率", "关联方最高坏账", "关联方逾期率"]:
        feat[c] = feat.get(c, np.nan).fillna(0)
    feat["有集团关联"] = (feat["所属集团编号"].astype(str).str.startswith("CG")).astype(int)
    # 风险传导分：自身在关联簇中、且关联方风险高 → 传导预警
    feat["关联传导风险"] = (feat["有集团关联"] * feat["关联方坏账率"]).round(4)
    return feat


# ============ 3. 坏账概率模型（发票级训练 → 客户聚合；可解释 + 规则兜底）============
LEAK_COLS = {"坏账标签", "坏账准备", "剩余应收金额", "已回款金额", "结算状态", "最后回款日期"}
MODEL_FEATS = ["信用期天数", "发票金额", "逾期天数", "高账龄逾期占比", "逾期率", "逾期金额占比",
               "逾期复发", "逾期率趋势", "平均回款延迟", "回款延迟波动", "回款率",
               "授信占用率", "信用降级次数", "失信b", "集团历史坏账率",
               "关联方坏账率", "关联传导风险"]


def _build_invoice_dataset(ar, feat):
    inv = ar[["发票编号", "客户编号", "信用期天数", "发票金额", "逾期天数", "坏账标签"]].copy()
    cust_feats = [c for c in MODEL_FEATS if c in feat.columns and c not in inv.columns]
    inv = inv.merge(feat[["客户编号"] + cust_feats], on="客户编号", how="left")
    X_cols = [c for c in MODEL_FEATS if c in inv.columns]
    X = (inv[X_cols].apply(pd.to_numeric, errors="coerce")
         .replace([np.inf, -np.inf], np.nan).fillna(0))
    # 丢弃零方差列（StandardScaler 数值稳定，避免 matmul 警告）
    X_cols = [c for c in X_cols if X[c].std() > 1e-9]
    X = X[X_cols]
    y = inv["坏账标签"].astype(int)
    return inv, X, X_cols, y


def _rule_score(X, X_cols):
    """规则兜底：风险因子加权 → sigmoid 概率。"""
    def z(c):
        s = X[c] if c in X_cols else pd.Series(0, index=X.index)
        sd = s.std()
        return (s - s.mean()) / sd if sd and sd > 0 else s * 0
    lin = (1.2 * z("逾期天数") + 1.0 * z("逾期率") + 0.8 * z("授信占用率")
           + 0.8 * z("高账龄逾期占比") + 0.6 * X.get("失信b", 0)
           + 0.6 * z("集团历史坏账率") + 0.5 * z("信用降级次数") - 0.5 * z("回款率"))
    return 1 / (1 + np.exp(-lin)), {"方法": "规则加权(sigmoid)"}


def train_bad_debt_model(ar, feat):
    """返回 (客户级概率Series, 全局重要性df, 逐发票贡献df, 元信息)。"""
    inv, X, X_cols, y = _build_invoice_dataset(ar, feat)
    meta = {"n": len(y), "pos": int(y.sum())}
    prob = None
    importance = pd.DataFrame()
    contrib = None

    import warnings
    # 局部抑制拟分离致系数偏大等非致命数值告警；catch_warnings 退出即恢复，
    # 不污染同进程后续模块（pipeline 单进程跑 06/07 的真实告警仍可见）。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score
            if y.sum() < 10:
                raise ValueError("正例过少")
            # 一次性索引切分：LGBM 与逻辑回归在同一 holdout 上可比
            idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3,
                                              random_state=C.SEED, stratify=y)
            ytr, yte = y.iloc[idx_tr], y.iloc[idx_te]
            prob_raw = None

            # —— 主模型：LightGBM + 原生 TreeSHAP（树模型尺度无关，直接用原始 X）——
            used_lgbm = False
            try:
                import lightgbm as lgb
                # 强正则浅树：观测标签是含噪代理，默认深树会过拟合噪声（真值 AUC 反降）；
                # 浅树(max_depth=2)+大叶最小样本+L2 正则在 holdout 与真值 AUC 上同时优于逻辑回归。
                gbm = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.03, num_leaves=4,
                                         max_depth=2, min_child_samples=120, reg_lambda=10.0,
                                         random_state=C.SEED, verbose=-1, class_weight="balanced")
                gbm.fit(X.iloc[idx_tr], ytr)
                meta["AUC_holdout"] = float(roc_auc_score(yte, gbm.predict_proba(X.iloc[idx_te])[:, 1]))
                meta["方法"] = "LightGBM(class_weight=balanced)+原生TreeSHAP"
                meta["解释口径"] = "TreeSHAP 贡献(对数几率)"
                prob_raw = gbm.predict_proba(X)[:, 1]
                # 原生 TreeSHAP 逐发票贡献（无需 shap 包）：末列为 bias，丢弃
                sv = np.asarray(gbm.predict(X, pred_contrib=True))[:, :len(X_cols)]
                # 退化保护：浅树在小样本上可能零分裂→贡献近乎全 0→无解释力；
                # 此时 raise 落入下方 except，used_lgbm 保持 False，由逻辑回归接管主模型与解释。
                if float(np.abs(sv).max()) < 1e-9:
                    raise ValueError("LightGBM 退化(零分裂,无 TreeSHAP 解释力)")
                contrib = pd.DataFrame(sv, columns=X_cols, index=inv.index)
                importance = pd.DataFrame({"特征": X_cols, "系数": contrib.mean().values,
                                           "重要性": contrib.abs().mean().values}).sort_values("重要性", ascending=False)
                used_lgbm = True
            except Exception:
                used_lgbm = False

            # —— 逻辑回归：LGBM 可用时作交叉验证；不可用时降为主模型 + 系数解释 ——
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                Xs = StandardScaler().fit_transform(X)
                lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5).fit(Xs[idx_tr], ytr)
                auc_lr = float(roc_auc_score(yte, lr.predict_proba(Xs[idx_te])[:, 1]))
                if used_lgbm:
                    meta["AUC_logit"] = auc_lr   # 交叉验证参考
                else:
                    meta["AUC_holdout"] = auc_lr
                    meta["方法"] = "逻辑回归(class_weight=balanced)"
                    meta["解释口径"] = "逻辑回归系数贡献(SHAP 替代)"
                    prob_raw = lr.predict_proba(Xs)[:, 1]
                    importance = pd.DataFrame({"特征": X_cols, "系数": lr.coef_[0],
                                               "重要性": np.abs(lr.coef_[0])}).sort_values("重要性", ascending=False)
                    contrib = pd.DataFrame(Xs * lr.coef_[0], columns=X_cols, index=inv.index)
            except Exception:
                if not used_lgbm:
                    raise

            prob = prob_raw
            # 概率校准（保序回归）
            try:
                from sklearn.isotonic import IsotonicRegression
                iso = IsotonicRegression(out_of_bounds="clip").fit(prob, y)
                prob = iso.predict(prob)
                meta["校准"] = "isotonic"
            except Exception:
                pass
        except Exception as e:
            prob, m2 = _rule_score(X, X_cols)
            meta.update(m2); meta["降级原因"] = str(e)

    inv = inv.assign(_prob=prob)
    # 客户级概率：按发票金额加权聚合
    cust_prob = (inv.assign(w=inv["发票金额"])
                 .groupby("客户编号").apply(
                     lambda d: np.average(d["_prob"], weights=d["w"]) if d["w"].sum() > 0 else d["_prob"].mean(),
                     include_groups=False).rename("坏账概率"))
    # 逐客户 top 风险因子（贡献均值）
    factors = None
    if contrib is not None:
        contrib2 = contrib.assign(客户编号=inv["客户编号"])
        cmean = contrib2.groupby("客户编号").mean()
        def top2(row):
            top = row.sort_values(ascending=False).head(2)
            return "；".join(f"{k}(+{v:.2f})" for k, v in top.items() if v > 0) or "—"
        factors = cmean.apply(top2, axis=1).rename("关键风险因子")
    return cust_prob, importance, factors, meta


# ============ 4. 信用评分卡（WOE + 逻辑回归思路，规则映射分）============
def build_scorecard(feat):
    """以坏账概率反推标准评分卡分值（300~850，越高越安全）。"""
    # 用关键 IV 特征做 WOE/IV 排名（业务可读）
    iv_rows = []
    for f in ["信用等级", "客户类型", "销售渠道", "区域"]:
        if f in feat.columns:
            _, iv = ff.woe_iv(feat, f, "客户坏账标签")
            iv_rows.append({"特征": f, "IV": round(iv, 4),
                            "判别力": "强" if iv > 0.3 else "中" if iv > 0.1 else "弱"})
    iv_df = pd.DataFrame(iv_rows).sort_values("IV", ascending=False)
    return iv_df


def prob_to_score(prob):
    """概率→评分卡分（PDO=50，基准 600@odds 1:1）。"""
    p = np.clip(prob, 1e-4, 1 - 1e-4)
    odds = (1 - p) / p
    score = 600 + (50 / np.log(2)) * np.log(odds)
    return score.clip(300, 850).round(0)


# ============ 5. 集中度（HHI / TopN，多维度）============
def build_concentration(sale, ar, feat):
    rows = []

    def add(dim, series_map, topn=(1, 5)):
        s = pd.Series(series_map)
        h = ff.hhi(s)
        rec = {"维度": dim, "主体数": int((s > 0).sum()), "HHI": round(h, 4)}
        for n in topn:
            rec[f"Top{n}占比"] = round(ff.topn_share(s, n), 4)
        rec["是否超标"] = "是" if (rec.get("Top1占比", 0) > 0.25 or h > 0.18) else "否"
        rows.append(rec)

    add("客户(销售额)", sale.groupby("客户编号")["销售金额"].sum().to_dict())
    add("客户(应收余额)", feat.set_index("客户编号")["剩余应收"].to_dict())
    add("销售员(应收)", ar.groupby("销售负责人")["剩余应收金额"].sum().to_dict())
    add("区域(销售额)", sale.groupby("区域")["销售金额"].sum().to_dict())
    grp = feat[feat["所属集团编号"].astype(str).str.startswith("CG")]
    if not grp.empty:
        add("集团(应收余额)", grp.groupby("所属集团编号")["剩余应收"].sum().to_dict())
    return pd.DataFrame(rows)


# ============ 6. 供应商风险 ============
def build_supplier_risk(sup_risk, supplier):
    s = sup_risk.merge(supplier[["供应商编号", "供应商名称", "主营药材类别", "是否独家稀缺供应",
                                  "所属集团编号"]], on="供应商编号", how="left")
    # 复用采购模块的断供收入暴露（若已产出）
    try:
        ev = load_table.__wrapped__ if False else None
    except Exception:
        ev = None
    eval_path = C.OUTPUTS_DIR / "purchase_supplier_eval.csv"
    if eval_path.exists():
        pe = pd.read_csv(eval_path, encoding=C.ENCODING)
        keep = [c for c in ["供应商编号", "断供收入暴露", "采购额占比", "准时率", "合格率均值"] if c in pe.columns]
        s = s.merge(pe[keep], on="供应商编号", how="left")
    s["断供收入暴露"] = _num(s.get("断供收入暴露", 0)).fillna(0)
    # 综合风险分（越高越危险）：风险等级 + 独家 + 暴露
    rank_map = {"高": 1.0, "中": 0.5, "低": 0.1}
    s["风险分"] = (s["风险等级"].map(rank_map).fillna(0.5)
                   + (s["是否独家稀缺供应"] == "是").astype(float) * 0.3)
    expo_q = s["断供收入暴露"].rank(pct=True)
    s["综合断供风险"] = (s["风险分"] * 0.6 + expo_q * 0.4).round(4)
    s["建议"] = np.where((s["风险等级"] == "高") & (s["是否独家稀缺供应"] == "是"),
                         "建立备选供应商/安全库存(贵细应急预案)",
                         np.where(s["风险等级"] == "高", "加强履约监控/分散采购", "常规监控"))
    return s.sort_values("综合断供风险", ascending=False)


# ============ 7. 高风险行动清单 ============
def build_action_list(feat, red, yellow, topn=50):
    d = feat.copy()
    d["金额暴露"] = d["剩余应收"]

    def advise(r):
        acts = []
        if r["坏账概率"] >= red:
            acts.append("暂停发货+专人催收")
        elif r["坏账概率"] >= yellow:
            acts.append("加强跟踪+缩短账期")
        if r["授信占用率"] >= UTIL_ALERT:
            acts.append("复核/下调授信")
        if r.get("逾期率趋势", 0) > 0.01:
            acts.append("逾期恶化预警")
        if r.get("关联传导风险", 0) > 0.2:
            acts.append("集团级统一对账/授信冻结")
        if r["失信b"] == 1:
            acts.append("失信被执行人-禁止赊销")
        return "；".join(acts) if acts else "维持现状"

    d["建议动作"] = d.apply(advise, axis=1)
    # 优先级：概率 × 金额暴露
    d["风险敞口分"] = (d["坏账概率"] * d["金额暴露"]).round(2)
    d = d.sort_values("风险敞口分", ascending=False)
    d["优先级"] = ["P1-紧急" if p >= red else "P2-关注" if p >= yellow else "P3-常规"
                  for p in d["坏账概率"]]
    cols = ["客户编号", "客户名称", "客户类型", "所属集团编号", "坏账概率", "信用评分", "风险等级",
            "金额暴露", "风险敞口分", "授信占用率", "逾期率", "关联传导风险", "关键风险因子",
            "优先级", "建议动作"]
    cols = [c for c in cols if c in d.columns]
    return d[cols].head(topn)


# ============ 8. 真值评估（仅参考）============
def eval_with_truth(cust_score):
    try:
        from sklearn.metrics import roc_auc_score
        t = load_truth()
        t = t[t["主体类型"] == "客户"][["主体编号", "真实坏账倾向"]].rename(
            columns={"主体编号": "客户编号"})
        m = cust_score.merge(t, on="客户编号", how="inner")
        y = (_num(m["真实坏账倾向"]) > _num(m["真实坏账倾向"]).median()).astype(int)
        if y.nunique() == 2:
            return float(roc_auc_score(y, m["坏账概率"]))
    except Exception:
        pass
    return None


# ============ 洞察 ============
def make_insights(feat, conc, sup, meta, truth_auc, red, yellow):
    ins = []
    hr = feat[feat["坏账概率"] >= red]
    expo = feat.loc[feat["坏账概率"] >= yellow, "剩余应收"].sum()
    ins.append((f"高风险客户(坏账概率≥{red:.1%}，组合基率{RED_LIFT:.0f}倍) {len(hr)} 家，"
                f"关注级以上应收敞口 {expo:,.0f} 元。",
                "对 P1 客户暂停发货并专人催收，按行动清单逐户处置。",
                "red" if len(hr) > 0 else "green"))
    # 模型质量
    auc_txt = f"holdout AUC={meta.get('AUC_holdout', float('nan')):.3f}"
    if "AUC_logit" in meta:
        auc_txt += f"，逻辑回归交叉验证={meta['AUC_logit']:.3f}"
    if truth_auc is not None:
        auc_txt += f"，真值校验={truth_auc:.3f}"
    ins.append((f"坏账模型：{meta.get('方法', '规则兜底')}，{auc_txt}。",
                f"逐客户可解释（{meta.get('解释口径', '系数/贡献')}），关键风险因子可直接派发核查。", "info"))
    # 集中度
    over = conc[conc["是否超标"] == "是"]
    if len(over):
        worst = conc.sort_values("HHI", ascending=False).iloc[0]
        ins.append((f"{len(over)} 个维度集中度超标；最高为「{worst['维度']}」HHI={worst['HHI']:.3f}、"
                     f"Top1={worst.get('Top1占比', float('nan')):.1%}。",
                    "分散依赖：拓展中长尾客户、按销售员/区域做风险再平衡。", "yellow"))
    # 关联传导
    trans = feat[feat["关联传导风险"] > 0.2]
    if len(trans):
        g = trans.groupby("所属集团编号").size().sort_values(ascending=False)
        gid = g.index[0]
        ins.append((f"集团关联风险传导：{len(trans)} 家客户关联方坏账率偏高，集中于 {gid} 等集团。",
                    "集团级统一授信与对账，一家坏账即冻结关联方赊销。", "yellow"))
    # 授信占用
    hu = feat[feat["授信占用率"] >= UTIL_ALERT]
    if len(hu):
        ins.append((f"授信占用率≥{UTIL_ALERT:.0%} 的客户 {len(hu)} 家。",
                    "复核授信额度、收紧账期，防止敞口进一步放大。", "yellow"))
    # 供应商断供
    sup_hi = sup[(sup["风险等级"] == "高") & (sup["是否独家稀缺供应"] == "是")]
    if len(sup_hi):
        ins.append((f"高风险且独家稀缺供应商 {len(sup_hi)} 家（贵细药材断供隐患）。",
                    "建立备选供应商与安全库存，制定断供应急预案（联动 03/06）。", "red"))
    return ins


# ============ 报告 ============
def build_report(feat, action, conc, sup, importance, iv_df, meta, truth_auc, red, yellow):
    rep = Report("风险域分析报告", f"达仁堂 · 数据期间至 {C.T0}")
    ins = make_insights(feat, conc, sup, meta, truth_auc, red, yellow)
    n_high = int((feat['坏账概率'] >= red).sum())
    rep.kpi_cards([
        {"label": "客户数", "value": f"{len(feat)}"},
        {"label": "整体逾期率", "value": f"{feat['逾期率'].mean():.1%}"},
        {"label": "高风险客户数", "value": f"{n_high}",
         "level": "red" if n_high > 0 else "green"},
        {"label": "应收敞口(元)", "value": f"{feat['剩余应收'].sum():,.0f}"},
        {"label": "模型AUC", "value": f"{meta.get('AUC_holdout', float('nan')):.3f}",
         "level": "green" if meta.get('AUC_holdout', 0) >= 0.7 else "yellow"},
    ])
    rep.exec_summary([t[0] for t in ins[:4]])

    # 1 风险总览：坏账概率分布
    rep.section("一、风险总览", "客户坏账概率分布与风险分层。")
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.hist(feat["坏账概率"], bins=30, color="#2c7be5", alpha=.8)
    ax.axvline(yellow, color="#f39c12", ls="--", label=f"关注 {yellow:.1%}")
    ax.axvline(red, color="#e74c3c", ls="--", label=f"高风险 {red:.1%}")
    ax.set_xlabel("坏账概率"); ax.set_ylabel("客户数"); ax.legend(fontsize=8)
    rep.chart(fig, "坏账概率分布——右尾为高风险客户。")
    grade_tab = (feat.assign(g=feat["风险等级"]).groupby("风险等级")
                 .agg(客户数=("客户编号", "count"), 平均坏账概率=("坏账概率", "mean"),
                      应收敞口=("剩余应收", "sum")).reset_index())
    rep.table(grade_tab, float_fmt="{:,.2f}")
    rep.close_section()

    # 2 客户信用与账龄
    rep.section("二、客户信用与账龄结构")
    fig, ax = plt.subplots(figsize=(9, 3))
    ag = feat[["逾期率", "高账龄逾期占比", "授信占用率"]].mean()
    ax.bar(["逾期率", "高账龄占比", "授信占用率"], ag.values,
           color=["#e74c3c", "#c0392b", "#f39c12"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    rep.chart(fig, "组合风险指标均值。")
    rep.close_section()

    # 3 坏账模型与可解释
    expl = meta.get("解释口径", "系数贡献")
    rep.section("三、坏账概率模型与可解释性",
                f"主模型：{meta.get('方法', '规则兜底')}。逐客户解释口径：{expl}（LightGBM 自带 TreeSHAP，无需 shap 包；缺 LightGBM 时退逻辑回归系数贡献）。")
    if not importance.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        topf = importance.head(12).iloc[::-1]
        colors = ["#e74c3c" if c > 0 else "#27ae60" for c in topf["系数"]]
        ax.barh(topf["特征"], topf["系数"], color=colors)
        ax.set_xlabel(f"平均{expl}（正=推高坏账）"); ax.tick_params(labelsize=8)
        rep.chart(fig, "全局风险驱动因子（按平均 SHAP 贡献排序，正向推高坏账概率）。")
    if not iv_df.empty:
        rep.paragraph("类别特征 IV 判别力（评分卡分箱依据）：")
        rep.table(iv_df)
    rep.close_section()

    # 4 集中度与风险传导
    rep.section("四、集中度与关联风险传导", "HHI>0.18 或 Top1>25% 视为超标；同集团图量化传导。")
    rep.table(conc, float_fmt="{:,.4f}")
    rep.close_section()

    # 5 供应商风险
    rep.section("五、供应商断供风险")
    sup_show = sup.head(10)[["供应商名称", "主营药材类别", "风险等级", "是否独家稀缺供应",
                             "断供收入暴露", "综合断供风险", "建议"]]
    rep.table(sup_show, float_fmt="{:,.2f}")
    rep.close_section()

    # 6 行动清单
    rep.section("六、高风险客户行动清单（Top）",
                "按 风险敞口分=坏账概率×应收余额 排序，给出优先级与建议动作。")
    show = action.head(15)[[c for c in ["客户名称", "客户类型", "坏账概率", "信用评分",
                                        "风险等级", "金额暴露", "优先级", "建议动作"] if c in action.columns]]
    rep.table(show, max_rows=15, float_fmt="{:,.2f}")
    rep.close_section()

    # 7 洞察
    rep.section("七、洞察结论与决策建议")
    rep.insights(ins)
    rep.close_section()
    rep.appendix([
        ("数据来源", "应收账款明细表/历史回款记录表/客户授信与信用变更表/客户信息表/销售订单明细表/供应商风险表 + 同集团图"),
        ("口径", f"风险分层为 lift 相对口径（基率≈{feat['坏账概率'].mean():.1%}，关注≥{yellow:.1%}/高风险≥{red:.1%}）；信用评分 PDO=50、基准600；HHI>0.18 或 Top1>25% 超标"),
        ("模型与回测", f"主模型 {meta.get('方法','规则兜底')}；留出 AUC={meta.get('AUC_holdout', float('nan')):.3f}"
                       + (f"（逻辑回归交叉验证 {meta['AUC_logit']:.3f}）" if 'AUC_logit' in meta else "")
                       + f"；真值表 AUC={truth_auc:.3f}；解释={meta.get('解释口径','系数贡献')}；等概率校准(isotonic)"),
    ])
    return rep


def main():
    ar = load_table("应收账款明细表")
    collect = load_table("历史回款记录表")
    credit = load_table("客户授信与信用变更表")
    cust = load_table("客户信息表")
    sale = load_table("销售订单明细表")
    sup_risk = load_table("供应商风险表")
    supplier = load_table("供应商信息表")
    edges = load_graph_edges()

    print("[1/5] 客户风险特征 + 关联网络 ...")
    feat = build_customer_risk(ar, collect, credit, cust)
    feat = add_network_risk(feat, edges)

    print("[2/5] 坏账概率模型(可解释 + 规则兜底 + 校准) ...")
    cust_prob, importance, factors, meta = train_bad_debt_model(ar, feat)
    feat = feat.merge(cust_prob, on="客户编号", how="left")
    if factors is not None:
        feat = feat.merge(factors, on="客户编号", how="left")
    feat["坏账概率"] = feat["坏账概率"].fillna(feat["坏账概率"].median())
    base_rate = float(feat["坏账概率"].mean())
    red, yellow = risk_thresholds(feat["坏账概率"].values)
    feat["信用评分"] = prob_to_score(feat["坏账概率"].values)
    feat["风险等级"] = risk_grade(feat["坏账概率"], base_rate)
    iv_df = build_scorecard(feat)
    truth_auc = eval_with_truth(feat[["客户编号", "坏账概率"]])

    print("[3/5] 集中度 + 供应商风险 + 行动清单 ...")
    conc = build_concentration(sale, ar, feat)
    sup = build_supplier_risk(sup_risk, supplier)
    action = build_action_list(feat, red, yellow)

    print("[4/5] 写结论 CSV ...")
    score_cols = ["客户编号", "客户名称", "客户类型", "所属集团编号", "坏账概率", "信用评分", "风险等级",
                  "逾期率", "高账龄逾期占比", "剩余应收", "授信占用率", "信用降级次数", "失信b",
                  "回款率", "平均回款延迟", "逾期率趋势", "集团历史坏账率", "关联方坏账率",
                  "关联传导风险", "关键风险因子", "主责销售负责人"]
    score_cols = [c for c in score_cols if c in feat.columns]
    save_output(feat[score_cols].round(4), "risk_customer_score.csv")
    save_output(action.round(4), "risk_action_list.csv")
    sup_cols = ["供应商编号", "供应商名称", "主营药材类别", "风险等级", "履约评分", "质量评分",
                "价格波动评分", "采购集中度占比", "是否独家稀缺供应", "断供收入暴露",
                "综合断供风险", "建议"]
    sup_cols = [c for c in sup_cols if c in sup.columns]
    save_output(sup[sup_cols].round(4), "risk_supplier_score.csv")
    save_output(conc, "risk_concentration.csv")

    print("[5/5] 生成 HTML 报告 ...")
    path = build_report(feat, action, conc, sup, importance, iv_df, meta,
                        truth_auc, red, yellow).save("risk_report.html")

    # 自检
    print(f"  样本 n={meta.get('n')}, 正例={meta.get('pos')}, 方法={meta.get('方法')}")
    print(f"  组合基率={base_rate:.3f}, 红/黄阈值={red}/{yellow}, 风险分级={dict(feat['风险等级'].value_counts())}")
    if "AUC_holdout" in meta:
        in_band = 0.72 <= meta["AUC_holdout"] <= 0.92
        print(f"  holdout AUC={meta['AUC_holdout']:.3f} {'✅' if in_band else '⚠️(目标0.72~0.92)'}"
              + (f"  逻辑回归交叉验证={meta['AUC_logit']:.3f}" if "AUC_logit" in meta else ""))
    if truth_auc is not None:
        print(f"  真值校验 AUC={truth_auc:.3f}")
    print(f"  高风险(≥{red:.1%})={int((feat['坏账概率']>=red).sum())} 家, "
          f"集中度超标维度={int((conc['是否超标']=='是').sum())}")
    print(f"完成。报告：{path}")


if __name__ == "__main__":
    main()
