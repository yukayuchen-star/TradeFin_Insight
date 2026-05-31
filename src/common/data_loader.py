# -*- coding: utf-8 -*-
"""统一数据加载层（修复 CLAUDE.md §4 路径/衔接缺陷）。

用法：
    from src.common.data_loader import load_table, load_graph_edges
    df = load_table("销售订单明细表")           # 自动 utf-8-sig + 日期解析 + 缓存
所有路径走 sim_config 常量，杜绝裸文件名 read_csv。
"""
from __future__ import annotations
import functools
import pandas as pd

from . import sim_config as C

# 友好名 → 文件名（不含扩展名）。与 simulate_data 落盘一致。
TABLES = {
    # 维度/主数据
    "客户信息表": "客户信息表", "供应商信息表": "供应商信息表",
    "中药材主数据表": "中药材主数据表", "成品主数据表": "成品主数据表",
    "BOM配方表": "BOM配方表", "日历表": "日历表", "中药材价格指数表": "中药材价格指数表",
    # 采购域
    "采购订单明细表": "采购订单明细表", "入库质检表": "入库质检表",
    "应付账款明细表": "应付账款明细表", "付款记录表": "付款记录表",
    # 生产域
    "生产订单表": "生产订单表", "投料明细表": "投料明细表",
    # 销售域
    "销售订单明细表": "销售订单明细表", "应收账款明细表": "应收账款明细表",
    "历史回款记录表": "历史回款记录表", "销售退货表": "销售退货表",
    # 库存/财务
    "库存月度表": "库存月度表", "财务月度汇总表": "财务月度汇总表",
    "现金流量月度表": "现金流量月度表", "月度应收账款周转天数": "月度应收账款周转天数",
    "月度应付账款周转天数": "月度应付账款周转天数",
    # 风险/外部
    "客户授信与信用变更表": "客户授信与信用变更表", "供应商风险表": "供应商风险表",
}


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """把列名以'日期'结尾的列解析为 datetime（'月份'/'季度' 保持字符串便于分组）。"""
    for col in df.columns:
        if str(col).endswith("日期"):
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@functools.lru_cache(maxsize=None)
def _load_cached(name: str, parse_dates: bool) -> pd.DataFrame:
    if name not in TABLES:
        raise KeyError(f"未知表名：{name}。可用：{sorted(TABLES)}")
    path = C.DATA_DIR / f"{TABLES[name]}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在；请先运行 `python -m src.common.simulate_data` 生成数据。")
    df = pd.read_csv(path, encoding=C.ENCODING)
    if parse_dates:
        df = _parse_dates(df)
    return df


def load_table(name: str, parse_dates: bool = True, copy: bool = True) -> pd.DataFrame:
    """加载结论表/明细表。默认返回副本（避免缓存被下游修改污染）。"""
    df = _load_cached(name, parse_dates)
    return df.copy() if copy else df


def load_graph_edges() -> pd.DataFrame:
    return pd.read_csv(C.GRAPH_DIR / "graph_edges.csv", encoding=C.ENCODING)


def load_graph_nodes() -> pd.DataFrame:
    return pd.read_csv(C.GRAPH_DIR / "graph_nodes.csv", encoding=C.ENCODING)


def load_truth() -> pd.DataFrame:
    """主体真值表（仅供模型评估，正式分析不应调用）。"""
    return pd.read_csv(C.EVAL_DIR / "主体真值表.csv", encoding=C.ENCODING)


def save_output(df: pd.DataFrame, filename: str) -> str:
    """写结论 CSV 到 outputs/（utf-8-sig）。"""
    C.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUTPUTS_DIR / filename
    df.to_csv(path, index=False, encoding=C.ENCODING)
    return str(path)


def clear_cache():
    _load_cached.cache_clear()
