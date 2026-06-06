# -*- coding: utf-8 -*-
"""特征工厂（PRD 09 算子库的统一实现）。

提供：分组聚合统计(C)、时序窗口(D)、间隔gap(D)、图谱特征(E)、WOE/IV(F)、特征筛选护栏。
所有函数无副作用、对缺失/小样本健壮、可复跑。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# ---- 自定义聚合算子（pandas 内置之外）----
def _cv(s):
    s = pd.to_numeric(s, errors="coerce"); m = s.mean()
    return s.std() / m if m not in (0, np.nan) and pd.notna(m) and m != 0 else np.nan

def _rng(s):
    s = pd.to_numeric(s, errors="coerce"); return s.max() - s.min()

def _q25(s): return pd.to_numeric(s, errors="coerce").quantile(0.25)
def _q75(s): return pd.to_numeric(s, errors="coerce").quantile(0.75)
def _last_minus_first(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return (s.iloc[-1] - s.iloc[0]) if len(s) else np.nan

# 全套聚合（案例5）：名称 -> pandas可识别字符串或callable
FULL_AGGS = {
    "count": "count", "nunique": "nunique", "sum": "sum", "mean": "mean",
    "median": "median", "min": "min", "max": "max", "std": "std", "var": "var",
    "skew": "skew", "kurt": pd.Series.kurt, "q25": _q25, "q75": _q75,
    "range": _rng, "cv": _cv, "last_minus_first": _last_minus_first,
}
BASIC_AGGS = ["count", "sum", "mean", "median", "min", "max", "std"]
DISTRIB_AGGS = ["mean", "median", "std", "min", "max", "skew", "kurt", "cv", "range"]


def group_agg(df, group_keys, value_cols, aggs=None, group_name=None, prefix_sep="_"):
    """算子C：对 value_cols 按 group_keys 施加多聚合，列名 {agg}_{col}_by_{groupname}。"""
    if isinstance(group_keys, str):
        group_keys = [group_keys]
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    if aggs is None:
        aggs = BASIC_AGGS
    funcs = [FULL_AGGS.get(a, a) for a in aggs]
    gname = group_name or "_".join(group_keys)
    out = df.groupby(group_keys)[value_cols].agg(funcs)
    # 扁平列名
    cols = []
    for col, agg in out.columns:
        aname = agg if isinstance(agg, str) else getattr(agg, "__name__", str(agg)).strip("_")
        # 还原自定义名
        rev = {v if isinstance(v, str) else getattr(v, "__name__", ""): k for k, v in FULL_AGGS.items()}
        aname = rev.get(aname, aname)
        cols.append(f"{aname}{prefix_sep}{col}{prefix_sep}by{prefix_sep}{gname}")
    out.columns = cols
    return out.reset_index()


def hhi(series):
    """集中度 HHI = Σ(占比²)。series 为各主体的金额/数量。"""
    s = pd.to_numeric(series, errors="coerce").fillna(0)
    tot = s.sum()
    if tot <= 0:
        return np.nan
    p = s / tot
    return float((p ** 2).sum())


def topn_share(series, n=1):
    s = pd.to_numeric(series, errors="coerce").fillna(0).sort_values(ascending=False)
    tot = s.sum()
    return float(s.head(n).sum() / tot) if tot > 0 else np.nan


def trend_slope(values):
    """算子D：序列线性回归斜率（按等间隔时间）。"""
    y = pd.to_numeric(pd.Series(values), errors="coerce").dropna().values
    if len(y) < 2:
        return np.nan
    x = np.arange(len(y))
    return float(np.polyfit(x, y, 1)[0])


def gap_stats(dates):
    """算子D（案例5）：相邻事件间隔(天)的 min/max/mean/std/median。"""
    d = pd.to_datetime(pd.Series(dates), errors="coerce").dropna().sort_values()
    if len(d) < 2:
        return {"gap_min": np.nan, "gap_max": np.nan, "gap_mean": np.nan,
                "gap_std": np.nan, "gap_median": np.nan}
    gaps = d.diff().dropna().dt.days
    return {"gap_min": float(gaps.min()), "gap_max": float(gaps.max()),
            "gap_mean": float(gaps.mean()), "gap_std": float(gaps.std()),
            "gap_median": float(gaps.median())}


def rolling_window_snapshot(df, key, period_col, value_col, windows=(3, 6, 12), agg="sum"):
    """算子D：按 key 取最近 w 个周期的聚合快照（period_col 为可排序的 'YYYY-MM'）。
    返回每个 key 一行：{agg}_{value}_last{w} 及 trend_{value}_last{w}（斜率）。"""
    panel = (df.groupby([key, period_col])[value_col].agg(agg)
             .reset_index().pivot(index=key, columns=period_col, values=value_col)
             .sort_index(axis=1))
    periods = list(panel.columns)
    rows = []
    for k, r in panel.iterrows():
        rec = {key: k}
        for w in windows:
            recent = r[periods[-w:]] if len(periods) >= w else r
            vals = pd.to_numeric(recent, errors="coerce").fillna(0)
            rec[f"{agg}_{value_col}_last{w}m"] = float(vals.sum() if agg == "sum" else vals.mean())
            rec[f"trend_{value_col}_last{w}m"] = trend_slope(vals.values)
        rows.append(rec)
    return pd.DataFrame(rows)


def stl_decompose(y, dates, period=12, robust=True):
    """算子D：STL 趋势/季节/残差分解（statsmodels）。
    缺库或样本 < 2 个季节周期 → 返回 (None, {})，由调用方降级。
    返回 (components_df[月份/原值/趋势/季节/残差], meta{季节强度/残差强度/趋势净变化})。"""
    try:
        from statsmodels.tsa.seasonal import STL
    except Exception:
        return None, {}
    ys = pd.to_numeric(pd.Series(list(y)), errors="coerce").astype(float)
    if ys.notna().sum() < 2 * period:   # 需≥2 周期的真实数据
        return None, {}
    # reindex 到连续月区间：缺月若不补会让 period 季节网格错位（把非相邻月当相邻）。
    months = pd.PeriodIndex(list(dates), freq="M")
    s0 = pd.Series(ys.values, index=months.to_timestamp())
    if months.has_duplicates:   # 重复月份取均值，避免 reindex 在重复标签上报错（可复用算子需对任意面板健壮）
        s0 = s0.groupby(level=0).mean()
    full = pd.period_range(months.min(), months.max(), freq="M")
    s = s0.reindex(full.to_timestamp()).interpolate().bfill().ffill()
    res = STL(s, period=period, robust=robust).fit()
    comp_full = pd.DataFrame({"月份": [str(p) for p in full], "原值": s.values,
                              "趋势": res.trend.values, "季节": res.seasonal.values,
                              "残差": res.resid.values})
    # 只返回原始输入月份的行：为修复网格而填充的缺月不外泄（避免下游对填充月误报异常）。
    keep = {str(p) for p in months}
    comp = comp_full[comp_full["月份"].isin(keep)].reset_index(drop=True)
    tot_sd = float(s.std()) or 1.0
    meta = {"季节强度": round(float(res.seasonal.std()) / tot_sd, 3),
            "残差强度": round(float(res.resid.std()) / tot_sd, 3),
            "趋势净变化": round(float(res.trend.iloc[-1] - res.trend.iloc[0]), 6)}
    return comp, meta


def stl_anomaly(panel, key, time_col, value_col, period=12, z=2.5, robust=True):
    """算子D：对每个 key 的月度序列做 STL，按残差 z 分数标记异常点（突增/突降）。
    panel 须为已聚合的长表 [key, time_col, value_col]（一行一个 key×月）。
    返回长表：key/月份/{value_col}/趋势/季节/残差/残差z/方向/是否STL异常；缺库或全部太短→空表。"""
    try:
        from statsmodels.tsa.seasonal import STL  # noqa: F401
    except Exception:
        return pd.DataFrame()
    rows = []
    for k, g in panel.sort_values(time_col).groupby(key):
        comp, _ = stl_decompose(g[value_col].values, list(g[time_col]), period=period, robust=robust)
        if comp is None:
            continue
        sd = comp["残差"].std() or 1.0
        comp[key] = k
        comp["残差z"] = (comp["残差"] / sd).round(3)
        comp["方向"] = np.where(comp["残差z"] > 0, "突增", "突降")
        comp["是否STL异常"] = (comp["残差z"].abs() > z).map({True: "是", False: "否"})
        rows.append(comp.rename(columns={"原值": value_col}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def graph_features(edges, edge_type=None, directed=False, weight_col="weight", prefix=""):
    """算子E：构图并返回每节点的度/加权度/中心性/PageRank/社区。
    networkx 缺失时退化为基于 groupby 的度/加权度。"""
    e = edges.copy()
    if edge_type is not None:
        e = e[e["edge_type"] == edge_type]
    if e.empty:
        return pd.DataFrame(columns=["node_id"])
    e[weight_col] = pd.to_numeric(e.get(weight_col, 1.0), errors="coerce").fillna(1.0)
    try:
        import networkx as nx
        G = nx.from_pandas_edgelist(
            e, "from_id", "to_id", edge_attr=[weight_col],
            create_using=nx.DiGraph if directed else nx.Graph)
        deg = dict(G.degree(weight=None))
        wdeg = dict(G.degree(weight=weight_col))
        rows = {n: {f"{prefix}degree": deg.get(n, 0),
                    f"{prefix}weighted_degree": wdeg.get(n, 0.0)} for n in G.nodes()}
        try:
            pr = nx.pagerank(G, weight=weight_col)
            for n, v in pr.items():
                rows[n][f"{prefix}pagerank"] = v
        except Exception:
            pass
        if not directed:
            try:
                comm = nx.community.greedy_modularity_communities(G, weight=weight_col)
                csize = {}
                cid_map = {}
                for cid, cset in enumerate(comm):
                    for n in cset:
                        cid_map[n] = cid; csize[n] = len(cset)
                for n in G.nodes():
                    rows[n][f"{prefix}community"] = cid_map.get(n, -1)
                    rows[n][f"{prefix}community_size"] = csize.get(n, 1)
                clus = nx.clustering(G)
                for n, v in clus.items():
                    rows[n][f"{prefix}clustering"] = v
            except Exception:
                pass
        else:
            ind = dict(G.in_degree()); outd = dict(G.out_degree())
            for n in G.nodes():
                rows[n][f"{prefix}in_degree"] = ind.get(n, 0)
                rows[n][f"{prefix}out_degree"] = outd.get(n, 0)
        df = pd.DataFrame.from_dict(rows, orient="index").reset_index().rename(columns={"index": "node_id"})
        return df
    except ImportError:
        # 兜底：仅度与加权度
        a = e.groupby("from_id")[weight_col].agg(["count", "sum"])
        b = e.groupby("to_id")[weight_col].agg(["count", "sum"])
        deg = a.add(b, fill_value=0)
        deg.columns = [f"{prefix}degree", f"{prefix}weighted_degree"]
        return deg.reset_index().rename(columns={"index": "node_id"})


def neighbor_agg(edges, node_attr, attr_col, edge_type=None, agg=("mean", "max", "std")):
    """算子E：1跳邻居属性聚合（如关联方平均逾期率）。node_attr: DataFrame[node_id, attr_col]。"""
    e = edges.copy()
    if edge_type is not None:
        e = e[e["edge_type"] == edge_type]
    if e.empty:
        return pd.DataFrame(columns=["node_id"])
    # 无向：两个方向都算邻居
    pairs = pd.concat([
        e[["from_id", "to_id"]].rename(columns={"from_id": "node_id", "to_id": "nb"}),
        e[["to_id", "from_id"]].rename(columns={"to_id": "node_id", "from_id": "nb"}),
    ], ignore_index=True)
    amap = node_attr.set_index("node_id")[attr_col]
    pairs["nb_attr"] = pairs["nb"].map(amap)
    out = pairs.groupby("node_id")["nb_attr"].agg(list(agg))
    out.columns = [f"nb_{a}_{attr_col}" for a in agg]
    return out.reset_index()


def woe_iv(df, feature, target, bins=10):
    """算子F：数值/类别特征的 WOE 表与 IV。返回 (woe_map_df, iv)。"""
    d = df[[feature, target]].copy()
    d[target] = pd.to_numeric(d[target], errors="coerce")
    if pd.api.types.is_numeric_dtype(d[feature]):
        try:
            d["_bin"] = pd.qcut(d[feature], q=bins, duplicates="drop")
        except Exception:
            d["_bin"] = pd.cut(d[feature], bins=min(bins, 5))
    else:
        d["_bin"] = d[feature].astype(str)
    g = d.groupby("_bin", observed=True)[target].agg(["count", "sum"])
    g.columns = ["total", "bad"]
    g["good"] = g["total"] - g["bad"]
    tot_bad, tot_good = g["bad"].sum(), g["good"].sum()
    g["bad_rate"] = g["bad"] / max(tot_bad, 1)
    g["good_rate"] = g["good"] / max(tot_good, 1)
    g["woe"] = np.log((g["good_rate"] + 1e-6) / (g["bad_rate"] + 1e-6))
    g["iv"] = (g["good_rate"] - g["bad_rate"]) * g["woe"]
    return g.reset_index(), float(g["iv"].sum())


def select_features(df, feature_cols, target=None, var_thresh=1e-8,
                    corr_thresh=0.95, top_k=None):
    """护栏（PRD 09 §4）：方差过滤 → 相关性去冗余 →（可选）按与target相关性排序取top_k。"""
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    # 方差过滤
    keep = [c for c in feature_cols if X[c].var(skipna=True) and X[c].var(skipna=True) > var_thresh]
    X = X[keep]
    # 相关性去冗余
    corr = X.corr().abs()
    drop = set()
    cols = list(X.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if cols[j] in drop or cols[i] in drop:
                continue
            if corr.iloc[i, j] >= corr_thresh:
                drop.add(cols[j])
    keep = [c for c in keep if c not in drop]
    # 按与target相关性排序取top_k
    if target is not None and target in df.columns and top_k:
        y = pd.to_numeric(df[target], errors="coerce")
        score = {c: abs(X[c].corr(y)) for c in keep}
        keep = sorted(keep, key=lambda c: (score.get(c) or 0), reverse=True)[:top_k]
    return keep
