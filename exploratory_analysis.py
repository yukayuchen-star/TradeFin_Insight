import pandas as pd
import numpy as np
import os

def load_raw_data():
    df_ar = pd.read_csv('应收账款明细表.csv')
    df_collection = pd.read_csv('历史回款记录表.csv')
    df_customer = pd.read_csv('客户信息表.csv')
    df_month = pd.read_csv('月度应收账款周转天数.csv')
    df_quarter = pd.read_csv('季度应收账款周转天数.csv')
    for col in ['开票日期', '到期日期', '当前日期']:
        if col in df_ar.columns:
            df_ar[col] = pd.to_datetime(df_ar[col], errors='coerce')
    for col in ['回款日期']:
        if col in df_collection.columns:
            df_collection[col] = pd.to_datetime(df_collection[col], errors='coerce')
    return df_ar, df_collection, df_customer, df_month, df_quarter

def build_rfm_segmentation(df_ar, df_collection):
    dfc = df_collection.copy()
    last_pay = dfc.groupby('客户编号')['回款日期'].max().rename('最近回款日期')
    freq = dfc.groupby('客户编号')['回款单号'].count().rename('回款频次')
    base = df_ar.groupby('客户编号').agg(
        年度订单金额=('发票金额', 'sum'),
        当前应收余额=('剩余应收金额', 'sum'),
        逾期占比=('是否逾期', lambda s: (s == '是').mean())
    )
    df = base.join(last_pay, how='left').join(freq, how='left')
    cur = pd.to_datetime(df_ar['当前日期'], errors='coerce').max()
    df['回款新近度天数'] = (cur - df['最近回款日期']).dt.days
    df['回款新近度天数'] = df['回款新近度天数'].fillna(df['回款新近度天数'].median())
    def norm(series):
        s = pd.to_numeric(series, errors='coerce').fillna(series.median())
        mx, mn = s.max(), s.min()
        if mx == mn:
            return pd.Series(0.5, index=s.index)
        return (s - mn) / (mx - mn)
    r = 1 - norm(df['回款新近度天数'])
    f = norm(df['回款频次'].fillna(0))
    m = norm(df['当前应收余额'])
    df['RFM_评分'] = (r * 0.4 + f * 0.3 + m * 0.3) * 100
    q1 = float(df['RFM_评分'].quantile(0.25))
    q2 = float(df['RFM_评分'].quantile(0.5))
    q3 = float(df['RFM_评分'].quantile(0.75))
    def tag(v):
        if v <= q1: return '低价值-低活跃'
        if v <= q2: return '中价值-中活跃'
        if v <= q3: return '高价值-中活跃'
        return '高价值-高活跃'
    df['RFM分群标签'] = df['RFM_评分'].apply(tag)
    df = df.reset_index().rename(columns={'index': '客户编号'})
    return df

def _bin_series_qcut(s, max_bins=10):
    s = pd.to_numeric(s, errors='coerce')
    uniq = s.dropna().nunique()
    bins = min(max_bins, max(2, uniq))
    try:
        binned = pd.qcut(s, q=bins, duplicates='drop')
    except Exception:
        binned = pd.cut(s, bins=bins)
    return binned

def _woe_iv_for_feature(df, feature, label_col):
    x = df[feature]
    y = df[label_col]
    if x.dtype == 'object' or x.dropna().nunique() <= 5:
        bins = x.fillna('NA')
    else:
        bins = _bin_series_qcut(x)
    tmp = pd.DataFrame({'分箱': bins, '标签': y})
    g = tmp.groupby('分箱', observed=True)['标签']
    bad = g.sum()
    cnt = g.count()
    good = cnt - bad
    tot_bad = bad.sum()
    tot_good = good.sum()
    bad_pct = (bad / (tot_bad + 1e-6)).replace([np.inf, -np.inf], np.nan)
    good_pct = (good / (tot_good + 1e-6)).replace([np.inf, -np.inf], np.nan)
    woe = np.log((good_pct + 1e-6) / (bad_pct + 1e-6))
    iv_comp = (good_pct - bad_pct) * woe
    iv = iv_comp.replace([np.inf, -np.inf], 0).sum()
    bin_index = list(bad.index)
    bin_edges = []
    for v in bin_index:
        try:
            left = getattr(v, 'left', None)
            right = getattr(v, 'right', None)
            if left is not None and right is not None:
                bin_edges.append(f"{float(left):.6g}-{float(right):.6g}")
            else:
                bin_edges.append(str(v))
        except Exception:
            bin_edges.append(str(v))
    map_df = pd.DataFrame({
        '分箱': [str(v) for v in bin_index],
        '分箱边界数值': bin_edges,
        '样本数': cnt.values,
        '坏样本数': bad.values,
        '好样本数': good.values,
        '坏占比': bad_pct.values,
        '好占比': good_pct.values,
        'WOE': woe.values,
        'IV分量': iv_comp.values
    })
    return iv, map_df, bins

def add_woe_features_explore(df_ar):
    df = df_ar.copy()
    df['坏账标签'] = ((df['是否逾期'] == '是') & (df['逾期天数'] >= 90) & (df['结算状态'] == '未结清')).astype(int)
    feat_list = ['信用期天数', '逾期天数', '距开票天数', '剩余应收金额', '发票金额']
    records = []
    details = []
    for f in feat_list:
        if f not in df.columns:
            continue
        iv, map_df, bins = _woe_iv_for_feature(df, f, '坏账标签')
        records.append({'特征': f, 'IV值': round(iv, 6), '分箱数': len(map_df)})
        wmap = dict(zip(map_df['分箱'].astype(str), map_df['WOE']))
        df[f'WOE_{f}'] = bins.astype(str).map(wmap)
        map_df = map_df.copy()
        map_df['特征'] = f
        details.append(map_df[['特征', '分箱', '样本数', '坏样本数', '好样本数', 'WOE', 'IV分量', '好占比', '坏占比', '分箱边界数值']])
    iv_summary = pd.DataFrame(records).sort_values('IV值', ascending=False)
    woe_detail = pd.concat(details, ignore_index=True) if details else pd.DataFrame(columns=['特征', '分箱', '样本数', '坏样本数', '好样本数', 'WOE', 'IV分量', '好占比', '坏占比', '分箱边界数值'])
    return df, iv_summary, woe_detail

def main():
    df_ar, df_collection, df_customer, df_month, df_quarter = load_raw_data()
    rfm = build_rfm_segmentation(df_ar, df_collection)
    df_woe, iv_sum, woe_detail = add_woe_features_explore(df_ar)
    print('探索分析完成（内存态），不生成中间表')
    print(f'RFM分群样本数: {len(rfm)}')
    print('IV Top5:')
    print(iv_sum.head(5))

if __name__ == '__main__':
    main()
