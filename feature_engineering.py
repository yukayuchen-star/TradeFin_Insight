import pandas as pd
import numpy as np

def load_data():
    """
    读取原始应收账款相关 CSV 文件并进行日期字段预处理。

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
        依次为应收账款明细表、历史回款记录表、客户信息表、月度应收账款周转天数表、季度应收账款周转天数表。
    """
    df_ar = pd.read_csv('应收账款明细表.csv')
    df_collection = pd.read_csv('历史回款记录表.csv')
    df_customer = pd.read_csv('客户信息表.csv')
    df_month = pd.read_csv('月度应收账款周转天数.csv')
    df_quarter = pd.read_csv('季度应收账款周转天数.csv')
    for col in ['开票日期', '到期日期', '最后回款日期', '当前日期']:
        if col in df_ar.columns:
            df_ar[col] = pd.to_datetime(df_ar[col], errors='coerce')
    for col in ['回款日期', '开票日期', '到期日期']:
        if col in df_collection.columns:
            df_collection[col] = pd.to_datetime(df_collection[col], errors='coerce')
    return df_ar, df_collection, df_customer, df_month, df_quarter

def engineer_invoice_features(df_ar):
    """
    在应收账款明细表上构造单票级别的基础特征，如回款比例、
    回款天数、信用期占用率等。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表，要求包含发票金额、已回款金额、开票日期、
        当前日期、逾期天数、信用期天数等字段。

    Returns
    -------
    pd.DataFrame
        增加了多项发票级别特征的应收账款明细表。
    """
    df_ar['回款比例'] = (df_ar['已回款金额'] / df_ar['发票金额']).replace([np.inf, -np.inf], np.nan)
    #在应收账款明细表中，如果还没有到最后回款日期，则应为空
    df_ar['实际回款天数'] = (df_ar['最后回款日期'] - df_ar['开票日期']).dt.days
    df_ar['距开票天数'] = (df_ar['当前日期'] - df_ar['开票日期']).dt.days
    df_ar['有效回款天数'] = df_ar['实际回款天数'].fillna((df_ar['当前日期'] - df_ar['开票日期']).dt.days)
    df_ar['回款时长/信用期比'] = df_ar.apply(
        lambda x: x['实际回款天数'] / x['信用期天数'] if pd.notnull(x['实际回款天数']) else 
        (x['逾期天数'] + x['信用期天数']) / x['信用期天数'], axis=1
    )
    df_ar['信用期占用率'] = df_ar['有效回款天数'] / df_ar['信用期天数']
    def score_overdue(days):
        if days <= 0: return 0
        if days <= 30: return 2
        if days <= 60: return 5
        if days <= 90: return 8
        return 10
    df_ar['逾期严重程度评分'] = df_ar['逾期天数'].apply(score_overdue)
    df_ar['集采逾期指示'] = df_ar.apply(lambda x: 1 if x['是否集采'] == '是' and x['是否逾期'] == '是' else 0, axis=1)
    return df_ar

def overdue_freq(x):
    """
    计算布尔/标识序列中“是”出现的频率。

    Parameters
    ----------
    x : pd.Series
        包含“是/否”或等价标识的序列。

    Returns
    -------
    float
        “是”所占的比例，范围在 0 到 1 之间。
    """
    return (x == '是').mean()

def aggregate_customer_features(df_ar, df_collection, df_customer):
    """
    基于应收账款明细和回款记录，按客户聚合生成客户级基础特征，
    包括销售规模、回款情况、逾期情况及时间窗口内统计等。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_collection : pd.DataFrame
        历史回款记录表。
    df_customer : pd.DataFrame
        客户信息表。

    Returns
    -------
    pd.DataFrame
        以客户为粒度的特征汇总表，包含客户画像和多期窗口统计特征。
    """
    current_date = df_ar['当前日期'].max()
    base = df_ar.groupby('客户编号').agg(
        发票笔数=('发票编号', 'count'),
        销售额合计=('发票金额', 'sum'),
        回款额合计=('已回款金额', 'sum'),
        应收余额合计=('剩余应收金额', 'sum'),
        最大逾期天数=('逾期天数', 'max'),
        平均逾期天数=('逾期天数', 'mean'),
        坏账准备合计=('坏账准备', 'sum')
    )
    overdue_cnt = df_ar.groupby('客户编号')['是否逾期'].apply(lambda x: (x == '是').sum()).rename('逾期发票数')
    base = base.join(overdue_cnt, how='left')
    base['逾期频率'] = base['逾期发票数'] / base['发票笔数']
    base['总体回款比例'] = (base['回款额合计'] / base['销售额合计']).replace([np.inf, -np.inf], np.nan)
    col_delay = df_collection.groupby('客户编号')['回款延迟天数'].mean().rename('平均回款延迟天数')
    base = base.join(col_delay, how='left')

    aggs = {
        '发票金额': ['sum', 'mean', 'max', 'std'],
        '已回款金额': ['sum', 'mean'],
        '剩余应收金额': ['sum', 'max'],
        '逾期天数': ['max', 'mean', 'std'],
        '是否逾期': [overdue_freq]
    }
    cust_agg_all = df_ar.groupby('客户编号').agg(aggs)
    def agg_cn_name(col_tuple, prefix):
        base_name, agg_name = col_tuple
        map_agg = {'sum': '合计', 'mean': '均值', 'max': '最大值', 'std': '波动', 'overdue_freq': '逾期频率'}
        return f"{prefix}_{base_name}_{map_agg.get(agg_name, agg_name)}"
    cust_agg_all.columns = [agg_cn_name(c, '全量') for c in cust_agg_all.columns]
    for months in [3, 6]:
        cutoff = current_date - pd.DateOffset(months=months)
        window_df = df_ar[df_ar['开票日期'] >= cutoff]
        win_agg = window_df.groupby('客户编号').agg(aggs)
        win_agg.columns = [agg_cn_name(c, f'近{months}月') for c in win_agg.columns]
        cust_agg_all = cust_agg_all.join(win_agg, how='left')

    cust_agg_all['逾期趋势_近3月'] = cust_agg_all['近3月_逾期天数_均值'] / (cust_agg_all['全量_逾期天数_均值'] + 0.1)
    cust_agg_all['销售趋势_近3月'] = cust_agg_all['近3月_发票金额_均值'] / (cust_agg_all['全量_发票金额_均值'] + 0.1)
    cust_agg_all['逾期波动度'] = cust_agg_all['全量_逾期天数_波动'] / (cust_agg_all['全量_逾期天数_均值'] + 0.1)

    total_ar_balance = df_ar['剩余应收金额'].sum()
    cust_agg_all['余额集中度'] = cust_agg_all['全量_剩余应收金额_合计'] / (total_ar_balance + 1e-6)

    df_profile = df_customer.merge(base.join(cust_agg_all, how='left'), on='客户编号', how='left')
    return df_profile

def build_basic_risk_model(df_profile):
    """
    基于简单规则为客户构建基础风险评分模型，包括信用等级、
    逾期频率、回款延迟和应收占比等维度。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与聚合特征表，需包含信用等级、逾期频率、
        平均回款延迟天数、应收余额合计和销售额合计等字段。

    Returns
    -------
    pd.DataFrame
        在输入画像表上追加基础风险分值及风险等级。
    """
    credit_map_basic = {'AAA': 0, 'AA': 1, 'A': 2, 'B': 4, 'C': 7, 'D': 10}
    df_profile['信用等级评分_基础'] = df_profile['信用等级'].map(credit_map_basic)
    def normalize(series):
        series = series.fillna(series.median())
        if series.max() == series.min(): return pd.Series(0, index=series.index)
        return (series - series.min()) / (series.max() - series.min())
    df_profile['逾期频率评分_基础'] = normalize(df_profile['逾期频率']) * 10
    df_profile['回款延迟评分_基础'] = normalize(df_profile['平均回款延迟天数'].fillna(30)) * 10
    df_profile['应收占比评分_基础'] = normalize((df_profile['应收余额合计'] / df_profile['销售额合计']).fillna(0)) * 10
    df_profile['风险总分_基础'] = (
        df_profile['信用等级评分_基础'] * 0.2 +
        df_profile['逾期频率评分_基础'] * 0.3 +
        df_profile['回款延迟评分_基础'] * 0.3 +
        df_profile['应收占比评分_基础'] * 0.2
    )
    def classify_risk_basic(score):
        if score < 3: return '低风险'
        if score < 6: return '中风险'
        return '高风险'
    df_profile['风险等级_基础'] = df_profile['风险总分_基础'].apply(classify_risk_basic)
    return df_profile

def build_advanced_risk_model(df_profile):
    """
    在基础风险模型之上，结合行为和经营特征构建更精细的风险评分，
    得到最终风险分和风险等级。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像和聚合特征表，要求包含信用等级、逾期频率、
        逾期趋势、余额集中度、逾期波动度等字段。

    Returns
    -------
    pd.DataFrame
        在输入画像表上追加固有风险分、行为风险分、经营风险分、
        最终风险分和风险等级。
    """
    def score_scale(series, reverse=False):
        series = series.fillna(series.median())
        if series.max() == series.min(): return pd.Series(5, index=series.index)
        res = (series - series.min()) / (series.max() - series.min()) * 10
        return 10 - res if reverse else res
    credit_map = {'AAA': 0, 'AA': 2, 'A': 4, 'B': 6, 'C': 8, 'D': 10}
    df_profile['固有风险分'] = df_profile['信用等级'].map(credit_map)
    df_profile['行为风险分'] = (
        score_scale(df_profile.get('全量_是否逾期_逾期频率', pd.Series(0, index=df_profile.index))) * 0.5 +
        score_scale(df_profile.get('逾期趋势_近3月', pd.Series(0, index=df_profile.index))) * 0.5
    )
    df_profile['经营风险分'] = (
        score_scale(df_profile.get('余额集中度', pd.Series(0, index=df_profile.index))) * 0.4 +
        score_scale(df_profile.get('逾期波动度', pd.Series(0, index=df_profile.index))) * 0.6
    )
    df_profile['最终风险分'] = (
        df_profile['固有风险分'] * 0.3 +
        df_profile['行为风险分'] * 0.4 +
        df_profile['经营风险分'] * 0.3
    )
    df_profile['风险等级'] = pd.cut(
        df_profile['最终风险分'],
        bins=[0, 3, 6, 10],
        labels=['低风险', '中风险', '高风险'],
        include_lowest=True
    )
    return df_profile

def join_dso_and_t12(df_profile, df_ar, df_collection, df_month, df_quarter):
    """
    将客户画像与最近 12 个月的销售、回款以及省份 DSO 指标进行整合，
    生成客户层面的周转率和相对省份的 DSO 差额等特征。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与聚合特征表。
    df_ar : pd.DataFrame
        应收账款明细表。
    df_collection : pd.DataFrame
        回款记录表。
    df_month : pd.DataFrame
        月度应收账款周转天数（DSO）统计表。
    df_quarter : pd.DataFrame
        季度应收账款周转天数（DSO）统计表。

    Returns
    -------
    pd.DataFrame
        在客户画像上补充近 12 月销售额、回款额、当前应收余额、
        逾期余额、客户 DSO、与省份最新 DSO 的差额等字段。
    """
    current_date = df_ar['当前日期'].max()
    cutoff_12m = current_date - pd.DateOffset(months=12)
    sales_12m = df_ar[df_ar['开票日期'] >= cutoff_12m].groupby('客户编号')['发票金额'].sum().rename('近12月销售额')
    col_12m = df_collection[df_collection['回款日期'] >= cutoff_12m].groupby('客户编号')['回款金额'].sum().rename('近12月回款额')
    bal = df_ar.groupby('客户编号')['剩余应收金额'].sum().rename('当前应收余额')
    overdue_bal = df_ar[df_ar['是否逾期'] == '是'].groupby('客户编号')['剩余应收金额'].sum().rename('逾期余额')
    df_profile = df_profile.join(sales_12m, how='left').join(col_12m, how='left').join(bal, how='left').join(overdue_bal, how='left')
    df_profile['应收周转率'] = (df_profile['近12月销售额'] / (df_profile['当前应收余额'] + 1e-6)).replace([np.inf, -np.inf], np.nan)
    df_profile['客户DSO天数'] = (df_profile['当前应收余额'] / (df_profile['近12月销售额'] + 1e-6) * 365).replace([np.inf, -np.inf], np.nan)
    df_profile['逾期占比'] = (df_profile['逾期余额'] / (df_profile['当前应收余额'] + 1e-6)).fillna(0)
    df_month = df_month.copy()
    df_month['月份_dt'] = pd.to_datetime(df_month['月份'], errors='coerce')
    latest_month = df_month.sort_values('月份_dt').groupby('省份').tail(1)
    province_month_dso = latest_month[['省份', 'DSO']].rename(columns={'DSO': '省份最新月DSO'})
    df_quarter = df_quarter.copy()
    df_quarter['年份'] = df_quarter['季度'].str[:4].astype(int)
    qnum = df_quarter['季度'].str.extract(r'Q(\\d)')[0].astype(float).fillna(0)
    df_quarter['季度序号'] = qnum.astype(int)
    df_quarter['排序键'] = df_quarter['年份'] * 10 + df_quarter['季度序号']
    latest_quarter = df_quarter.sort_values('排序键').groupby('省份').tail(1)
    province_quarter_dso = latest_quarter[['省份', 'DSO']].rename(columns={'DSO': '省份最新季DSO'})
    df_profile = df_profile.merge(province_month_dso, on='省份', how='left').merge(province_quarter_dso, on='省份', how='left')
    df_profile['DSO相对省份差额'] = df_profile['客户DSO天数'] - df_profile['省份最新月DSO']
    return df_profile

def build_rfa_segmentation(df_profile, df_collection):
    """
    基于回款记录构建 RFA（新近度、频率、金额）三维分群，
    为客户打上价值-活跃度-新近度组合标签。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与聚合特征表，需要包含客户应收余额等字段。
    df_collection : pd.DataFrame
        历史回款记录表，需包含回款日期和回款单号等字段。

    Returns
    -------
    pd.DataFrame
        在客户画像上追加最近回款日期、近 90 天回款频次、
        回款新近度天数及 RFA 分群标签。
    """
    last_pay = df_collection.groupby('客户编号')['回款日期'].max().rename('最近回款日期')
    freq_90d = df_collection[df_collection['回款日期'] >= (df_collection['回款日期'].max() - pd.DateOffset(days=90))].groupby('客户编号')['回款单号'].count().rename('近90天回款频次')
    df_profile = df_profile.join(last_pay, how='left').join(freq_90d, how='left')
    df_profile['回款新近度天数'] = (df_profile['最近回款日期'].max() - df_profile['最近回款日期']).dt.days
    df_profile['回款新近度天数'] = df_profile['回款新近度天数'].fillna(df_profile['回款新近度天数'].median())
    def rfa(recency, freq, amount):
        r = '近' if recency <= df_profile['回款新近度天数'].median() else '久'
        f = '活跃' if (freq or 0) >= df_profile['近90天回款频次'].fillna(0).median() else '不活跃'
        a = '高价值' if (amount or 0) >= df_profile['当前应收余额'].fillna(0).median() else '低价值'
        return f'{a}-{f}-{r}'
    df_profile['RFA分群标签'] = df_profile.apply(lambda x: rfa(x['回款新近度天数'], x['近90天回款频次'], x['当前应收余额']), axis=1)
    return df_profile

def classify_overdue_cause(df_profile):
    """
    根据客户信用等级、逾期占比、逾期波动等信息，判断客户逾期的主导原因，
    输出如“客户信用”“结算政策/品种属性”“流程与执行”“一般经营”等标签。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与风险特征表。

    Returns
    -------
    pd.DataFrame
        在输入画像表上追加“逾期主因”字段。
    """
    cause = []
    for _, x in df_profile.iterrows():
        credit_low = x['信用等级'] in ['C', 'D']
        vbp_flag = (x.get('全量_是否逾期_逾期频率', 0) or 0) > 0.3
        if credit_low and (x.get('逾期占比', 0) or 0) > 0.3:
            cause.append('客户信用')
        elif vbp_flag:
            cause.append('结算政策/品种属性')
        elif (x.get('逾期波动度', 0) or 0) > (df_profile['逾期波动度'].median() if '逾期波动度' in df_profile.columns else 0.1):
            cause.append('流程与执行')
        else:
            cause.append('一般经营')
    df_profile['逾期主因'] = cause
    return df_profile

def build_scorecard(df_profile):
    """
    构建评分卡式风险评分，将信用等级、逾期占比、DSO 差额、
    逾期趋势、逾期波动度和余额集中度等指标综合为一维风险分。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与风险特征表。

    Returns
    -------
    pd.DataFrame
        在输入画像表上追加评分卡各分项及总分、风险等级。
    """
    def s(series):
        series = series.fillna(series.median())
        if series.max() == series.min(): return pd.Series(5, index=series.index)
        return (series - series.min()) / (series.max() - series.min()) * 10
    credit_map = {'AAA': 0, 'AA': 2, 'A': 4, 'B': 6, 'C': 8, 'D': 10}
    df_profile['评分卡_信用评分'] = pd.Series(df_profile['信用等级']).map(credit_map)
    df_profile['评分卡_逾期占比评分'] = s(df_profile.get('逾期占比', pd.Series(0, index=df_profile.index)))
    df_profile['评分卡_DSO差额评分'] = s(df_profile.get('DSO相对省份差额', pd.Series(0, index=df_profile.index)))
    df_profile['评分卡_趋势评分'] = s(df_profile.get('逾期趋势_近3月', pd.Series(0, index=df_profile.index)))
    df_profile['评分卡_波动评分'] = s(df_profile.get('逾期波动度', pd.Series(0, index=df_profile.index)))
    df_profile['评分卡_集中度评分'] = s(df_profile.get('余额集中度', pd.Series(0, index=df_profile.index)))
    df_profile['评分卡风险分'] = (
        df_profile['评分卡_信用评分'] * 0.25 +
        df_profile['评分卡_逾期占比评分'] * 0.25 +
        df_profile['评分卡_DSO差额评分'] * 0.15 +
        df_profile['评分卡_趋势评分'] * 0.15 +
        df_profile['评分卡_波动评分'] * 0.1 +
        df_profile['评分卡_集中度评分'] * 0.1
    )
    df_profile['评分卡风险等级'] = pd.cut(
        df_profile['评分卡风险分'],
        bins=[0, 3, 6, 8, 10],
        labels=['低风险', '中风险', '高风险', '极高风险'],
        include_lowest=True
    )
    return df_profile

def derive_professional_features(df_ar, df_collection):
    """
    从业务维度挖掘更专业的客户特征，例如产品多样性、账龄结构、
    月度逾期率趋势、回款间隔特征以及集采逾期频率等。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_collection : pd.DataFrame
        回款记录表。

    Returns
    -------
    pd.DataFrame
        以客户为索引的专业特征表，每行对应一个客户编号。
    """
    df = df_ar.copy()
    df['月份'] = pd.to_datetime(df['开票日期']).dt.to_period('M').astype(str)
    df['逾期余额'] = np.where(df['是否逾期'] == '是', df['剩余应收金额'], 0.0)
    g_prod = df.groupby(['客户编号', '产品类别']).size().rename('cnt').reset_index()
    total = g_prod.groupby('客户编号')['cnt'].sum().rename('total')
    g_prod = g_prod.merge(total, on='客户编号', how='left')
    g_prod['p'] = g_prod['cnt'] / (g_prod['total'] + 1e-6)
    ent = g_prod.groupby('客户编号')['p'].apply(lambda s: float(-(s * np.log(s + 1e-6)).sum())).rename('产品多样性指数')
    top1 = g_prod.groupby('客户编号')['p'].max().rename('产品Top1占比')
    g_inv = df.groupby('客户编号')['发票金额'].agg(['mean', 'std'])
    cv = (g_inv['std'] / (g_inv['mean'] + 1e-6)).rename('发票金额变异系数')
    q75 = df.groupby('客户编号')['发票金额'].quantile(0.75)
    q25 = df.groupby('客户编号')['发票金额'].quantile(0.25)
    qratio = (q75 / (q25.replace(0, np.nan) + 1e-6)).fillna(1.0).rename('发票金额分位比_Q75_Q25')
    contracts = df.groupby('客户编号')['合同编号'].nunique().rename('合同数量')
    aging = df[['客户编号', '逾期区间']].copy()
    def bucket(v):
        if pd.isna(v): return '未逾期'
        s = str(v)
        if '0-30' in s: return '0_30'
        if '31-60' in s or '30-60' in s: return '31_60'
        if '61-90' in s: return '61_90'
        if '91-120' in s or '90-120' in s: return '90_120'
        if '120' in s: return '120以上'
        return '其他'
    aging['桶'] = aging['逾期区间'].apply(bucket)
    cnts = aging.groupby(['客户编号', '桶']).size().unstack().fillna(0)
    cnts = cnts.div(cnts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    rename_map = {'0_30': '账龄_0_30占比', '31_60': '账龄_31_60占比', '61_90': '账龄_61_90占比', '90_120': '账龄_90_120占比', '120以上': '账龄_120以上占比', '未逾期': '账龄_未逾期占比', '其他': '账龄_其他占比'}
    cnts = cnts.rename(columns=rename_map)
    monthly = df.groupby(['客户编号', '月份']).agg(逾期余额合计=('逾期余额', 'sum'), 应收余额合计=('剩余应收金额', 'sum')).reset_index()
    monthly['逾期率'] = monthly['逾期余额合计'] / (monthly['应收余额合计'] + 1e-6)
    sl = monthly.sort_values('月份').groupby('客户编号')['逾期率'].apply(
        lambda s: float(np.polyfit(np.arange(1, len(s) + 1, dtype=float), s.values.astype(float), 1)[0]) if len(s) >= 3 else 0.0
    ).rename('月度逾期率趋势斜率')
    dfc = df_collection.copy()
    dfc = dfc.sort_values(['客户编号', '回款日期'])
    dfc['间隔'] = dfc.groupby('客户编号')['回款日期'].diff().dt.days
    inter = dfc.groupby('客户编号')['间隔'].agg(['mean', 'median', 'max']).rename(columns={'mean': '回款间隔_均值', 'median': '回款间隔_中位数', 'max': '回款间隔_最大值'})
    inter = inter.fillna(inter.median())
    jcc = df.copy()
    jcc['集采逾期'] = ((jcc['是否集采'] == '是') & (jcc['是否逾期'] == '是')).astype(int)
    jcf = jcc.groupby('客户编号')['集采逾期'].mean().rename('集采逾期频率')
    out = pd.DataFrame(index=df['客户编号'].unique())
    out = out.join(ent, how='left').join(top1, how='left').join(cv, how='left').join(qratio, how='left').join(contracts, how='left').join(cnts, how='left').join(sl, how='left').join(inter, how='left').join(jcf, how='left')
    out = out.reset_index().rename(columns={'index': '客户编号'})
    return out

def derive_binning_features(df_ar, bins=5):
    """
    对关键数值字段进行分箱编码，将连续变量转换为有序类别特征，
    便于建模或可视化分析。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    bins : int, optional
        期望的分箱数量，默认 5。

    Returns
    -------
    pd.DataFrame
        在原始明细表基础上新增“_分箱”后缀的分箱特征列。
    """
    df = df_ar.copy()
    cols = ['逾期天数', '距开票天数', '剩余应收金额', '发票金额', '信用期天数']
    for c in cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors='coerce')
            try:
                b = pd.qcut(s, q=bins, duplicates='drop')
            except Exception:
                uniq = s.dropna().nunique()
                use = min(bins, max(2, uniq))
                b = pd.cut(s, bins=use)
            df[f'{c}_分箱'] = pd.Categorical(b).codes
    return df

def derive_polynomial_features(df_ar):
    """
    基于原始数值特征构造二次项和交互项，用于增强模型的非线性表达能力。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。

    Returns
    -------
    pd.DataFrame
        在原始明细表基础上新增平方项和交互项特征。
    """
    df = df_ar.copy()
    if '逾期天数' in df.columns:
        df['逾期天数_平方'] = pd.to_numeric(df['逾期天数'], errors='coerce') ** 2
    if '信用期占用率' in df.columns:
        df['信用期占用率_平方'] = pd.to_numeric(df['信用期占用率'], errors='coerce') ** 2
    if '回款比例' in df.columns:
        df['回款比例_平方'] = pd.to_numeric(df['回款比例'], errors='coerce') ** 2
    if {'逾期天数', '信用期占用率'}.issubset(df.columns):
        df['交互_逾期天数_信用期占用率'] = pd.to_numeric(df['逾期天数'], errors='coerce') * pd.to_numeric(df['信用期占用率'], errors='coerce')
    if {'信用期占用率', '回款比例'}.issubset(df.columns):
        df['交互_信用期占用率_回款比例'] = pd.to_numeric(df['信用期占用率'], errors='coerce') * pd.to_numeric(df['回款比例'], errors='coerce')
    if {'逾期天数', '回款比例'}.issubset(df.columns):
        df['交互_逾期天数_回款比例'] = pd.to_numeric(df['逾期天数'], errors='coerce') * pd.to_numeric(df['回款比例'], errors='coerce')
    return df

def derive_tfidf_features(df_ar):
    """
    将“客户-产品类别”的出现关系视为文本进行 TF-IDF 计算，
    度量客户在产品结构上的集中度与偏好。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表，需包含客户编号和产品类别字段。

    Returns
    -------
    pd.DataFrame
        以客户为粒度的 TF-IDF 特征表，包含总权重和 TOP1 权重等指标。
    """
    df = df_ar.copy()
    gp = df.groupby(['客户编号', '产品类别']).size().rename('cnt').reset_index()
    tot = gp.groupby('客户编号')['cnt'].sum().rename('total')
    gp = gp.merge(tot, on='客户编号', how='left')
    gp['tf'] = gp['cnt'] / (gp['total'] + 1e-6)
    cust_cat = df[['客户编号', '产品类别']].drop_duplicates()
    df_cat = cust_cat.groupby('产品类别')['客户编号'].nunique().rename('df_cat')
    n_cust = cust_cat['客户编号'].nunique()
    idf = np.log(n_cust / (df_cat + 1e-6))
    idf = idf.reindex(gp['产品类别'].unique()).fillna(0)
    idf_map = idf.to_dict()
    gp['tfidf'] = gp['tf'] * gp['产品类别'].map(idf_map)
    stat = gp.groupby('客户编号')['tfidf'].agg(['sum', 'max']).rename(columns={'sum': 'TFIDF_产品_总权重', 'max': 'TFIDF_产品_TOP1'})
    stat = stat.reset_index()
    return stat

def derive_group_features(df_profile):
    """
    在客户画像表上计算省份内部的分位特征，将客户的逾期占比、
    DSO 在所属省份中的相对位置进行标准化。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像与风险特征表，需要包含客户编号、省份、
        逾期占比和客户 DSO 天数等字段。

    Returns
    -------
    pd.DataFrame
        仅保留客户编号及若干省份分位特征的表，可与画像表再行关联。
    """
    df = df_profile.copy()
    def pctl(s):
        s = pd.to_numeric(s, errors='coerce')
        return s.rank(pct=True)
    out = pd.DataFrame({'客户编号': df['客户编号']})
    if '省份' in df.columns and '逾期占比' in df.columns:
        out['省份_逾期占比分位'] = df.groupby('省份')['逾期占比'].transform(pctl)
    if '省份' in df.columns and '客户DSO天数' in df.columns:
        out['省份_DSO分位'] = df.groupby('省份')['客户DSO天数'].transform(pctl)
    if '区域' in df.columns and '逾期占比' in df.columns:
        out['区域_逾期占比分位'] = df.groupby('区域')['逾期占比'].transform(pctl)
    if '销售负责人' in df.columns and '逾期占比' in df.columns:
        out['负责人_逾期占比均值'] = df.groupby('销售负责人')['逾期占比'].transform('mean')
        out['负责人_逾期占比分位'] = df.groupby('销售负责人')['逾期占比'].transform(pctl)
    if '省份' in df.columns and '余额集中度' in df.columns:
        out['省份_余额集中度分位'] = df.groupby('省份')['余额集中度'].transform(pctl)
    if '医院等级' in df.columns and '逾期占比' in df.columns:
        out['医院等级_逾期占比分位'] = df.groupby('医院等级')['逾期占比'].transform(pctl)
    return out

def derive_time_series_features(df_ar, df_collection, window=6):
    """
    基于月度应收与回款数据构造时间序列特征，刻画近若干月
    逾期率、应收余额和回款行为的趋势与波动。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表，需包含开票日期、是否逾期、剩余应收金额、
        发票金额等字段。
    df_collection : pd.DataFrame
        回款记录表，需包含回款日期和回款金额字段。
    window : int, optional
        近几个月的窗口长度，默认 6 月。

    Returns
    -------
    pd.DataFrame
        以客户编号为粒度的时间序列统计特征表，包含近 window 月
        逾期率均值、波动、斜率以及应收余额和回款的相关指标。
    """
    df = df_ar.copy()
    df['月份'] = pd.to_datetime(df['开票日期']).dt.to_period('M').astype(str)
    df['逾期余额'] = np.where(df['是否逾期'] == '是', df['剩余应收金额'], 0.0)
    m_ar = df.groupby(['客户编号', '月份']).agg(销售额合计=('发票金额', 'sum'), 应收余额合计=('剩余应收金额', 'sum'), 逾期余额合计=('逾期余额', 'sum')).reset_index()
    m_ar['逾期率'] = m_ar['逾期余额合计'] / (m_ar['应收余额合计'] + 1e-6)
    dfc = df_collection.copy()
    dfc['月份'] = pd.to_datetime(dfc['回款日期']).dt.to_period('M').astype(str)
    m_col = dfc.groupby(['客户编号', '月份'])['回款金额'].sum().rename('回款额合计').reset_index()
    m = m_ar.merge(m_col, on=['客户编号', '月份'], how='left').fillna({'回款额合计': 0})
    def last_n(grp, col):
        vals = grp[col].tail(window).values.astype(float)
        if len(vals) == 0: return np.array([0.0])
        return vals
    def slope_vals(vals):
        n = len(vals)
        if n < 3: return 0.0
        x = np.arange(1, n + 1, dtype=float)
        return float(np.polyfit(x, vals, 1)[0])
    feats = []
    for cid, g in m.sort_values('月份').groupby('客户编号'):
        o6 = last_n(g, '逾期率')
        c6 = last_n(g, '回款额合计')
        b6 = last_n(g, '应收余额合计')
        s6 = last_n(g, '销售额合计')
        f = {
            '客户编号': cid,
            '近6月逾期率均值': float(np.nanmean(o6)),
            '近6月逾期率标准差': float(np.nanstd(o6)),
            '近6月逾期率斜率': slope_vals(o6),
            '近6月应收余额斜率': slope_vals(b6),
            '近6月回款波动度': float(np.nanstd(c6)),
            '近6月销售回款比均值': float(np.nanmean(s6 / (c6 + 1e-6)))
        }
        feats.append(f)
    out = pd.DataFrame(feats)
    return out

def derive_invoice_concentration_features(df_ar):
    """
    按客户计算发票金额集中度特征，衡量发票金额在少数大额票据上
    的集中程度，包括 Top3/Top5 占比和金额的基尼系数。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表，需包含客户编号和发票金额字段。

    Returns
    -------
    pd.DataFrame
        以客户为粒度的发票集中度特征表。
    """
    df = df_ar.copy()
    def gini(x):
        x = np.array(x, dtype=float)
        x = x[x > 0]
        n = len(x)
        s = x.sum()
        if n <= 1 or s == 0: return 0.0
        xs = np.sort(x)
        idx = np.arange(1, n + 1)
        return float((n + 1 - 2 * (np.sum(idx * xs) / s)) / n)
    feats = []
    for cid, g in df.groupby('客户编号'):
        vals = g['发票金额'].values.astype(float)
        tot = float(vals.sum())
        top3 = float(np.sort(vals)[-3:].sum()) if len(vals) >= 3 else float(vals.sum())
        top5 = float(np.sort(vals)[-5:].sum()) if len(vals) >= 5 else float(vals.sum())
        f = {
            '客户编号': cid,
            '发票集中度Top3占比': (top3 / (tot + 1e-6)) if tot > 0 else 0.0,
            '发票集中度Top5占比': (top5 / (tot + 1e-6)) if tot > 0 else 0.0,
            '发票金额基尼系数': gini(vals)
        }
        feats.append(f)
    out = pd.DataFrame(feats)
    return out

def derive_loan_risk_features(df_ar, df_profile):
    """
    综合逾期复发、90 天以上逾期占比、产品和账龄集中度、医院等级
    担保能力以及额度使用率和回款表现，构造“类授信/贷款”风险相关特征。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_profile : pd.DataFrame
        客户画像表，用于补充总体回款比例、平均回款延迟等字段。

    Returns
    -------
    pd.DataFrame
        以客户编号为粒度的贷款风险特征表，包括逾期复发率、逾期90天以上占比、
        产品类别HHI、账龄集中度HHI、担保能力评分、信用限额占用率、还款能力评分等。
    """
    df = df_ar.copy()
    df['月份_dt'] = pd.to_datetime(df['开票日期'], errors='coerce').dt.to_period('M')
    current_date = pd.to_datetime(df['当前日期'], errors='coerce').max()
    cutoff = (current_date - pd.DateOffset(months=12)).to_period('M') if pd.notnull(current_date) else df['月份_dt'].max()
    df['月份'] = df['月份_dt'].astype(str)
    df['逾期标识'] = (df['是否逾期'] == '是').astype(int)
    mo = df.groupby(['客户编号', '月份'])['逾期标识'].max().reset_index()
    mo['月份_dt'] = pd.to_datetime(mo['月份'], errors='coerce').dt.to_period('M')
    mo = mo[mo['月份_dt'] >= cutoff]
    mo_sorted = mo.sort_values(['客户编号', '月份_dt'])
    arrs = mo_sorted.groupby('客户编号')['逾期标识'].apply(list)
    def recur_list(arr):
        if len(arr) <= 1: return 0.0
        pairs = int(np.sum(np.array(arr[:-1]) * np.array(arr[1:])))
        denom = int(np.sum(arr) - 1)
        if denom <= 0: return 0.0
        return float(pairs / (denom + 1e-6))
    rr = arrs.apply(recur_list).rename('逾期复发率_近12月')
    over90 = df[df['逾期天数'] >= 90]
    a90 = over90.groupby('客户编号')['剩余应收金额'].sum().rename('逾期90余额')
    bal = df.groupby('客户编号')['剩余应收金额'].sum().rename('当前应收余额_tmp')
    ratio90 = (a90 / (bal + 1e-6)).fillna(0).rename('逾期90天以上占比')
    g_cnt = df.groupby(['客户编号', '产品类别']).size().rename('cnt').reset_index()
    tot = g_cnt.groupby('客户编号')['cnt'].sum().rename('total')
    g_cnt = g_cnt.merge(tot, on='客户编号', how='left')
    g_cnt['p'] = g_cnt['cnt'] / (g_cnt['total'] + 1e-6)
    hhi_prod = g_cnt.groupby('客户编号')['p'].apply(lambda s: float(np.sum((s.values) ** 2))).rename('产品类别HHI')
    aging = df[['客户编号', '逾期区间']].copy()
    def bucket(v):
        if pd.isna(v): return '未逾期'
        s = str(v)
        if '0-30' in s or '1-30' in s: return '0_30'
        if '31-60' in s or '30-60' in s: return '31_60'
        if '61-90' in s: return '61_90'
        if '91-120' in s or '90-120' in s: return '90_120'
        if '180' in s or '120' in s: return '120以上'
        return '其他'
    aging['桶'] = aging['逾期区间'].apply(bucket)
    cnts = aging.groupby(['客户编号', '桶']).size().unstack().fillna(0)
    cnts = cnts.div(cnts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    hhi_age = cnts.apply(lambda r: float(np.sum((r.values) ** 2)), axis=1).rename('账龄集中度HHI')
    level_mode = df.groupby('客户编号')['医院等级'].agg(lambda s: s.mode().iat[0] if len(s.mode()) > 0 else '')
    level_map = {'三甲': 10, '三乙': 8, '二甲': 7, '二乙': 5, '社区卫生中心': 4}
    guarantee = pd.Series(level_mode).map(level_map).fillna(6).rename('担保能力评分')
    prof = df_profile.set_index('客户编号')
    lim_util = (prof.get('当前应收余额', pd.Series(0, index=prof.index)) / (prof.get('年度订单金额', pd.Series(0, index=prof.index)) + 1e-6)).rename('信用限额占用率')
    def norm(series):
        series = pd.to_numeric(series, errors='coerce')
        series = series.fillna(series.median())
        mx, mn = series.max(), series.min()
        if mx == mn:
            return pd.Series(0.5, index=series.index)
        return (series - mn) / (mx - mn)
    rep = norm(prof.get('总体回款比例', pd.Series(0, index=prof.index)))
    delay = norm(prof.get('平均回款延迟天数', pd.Series(30, index=prof.index)).fillna(30))
    sr6 = norm(prof.get('近6月销售回款比均值', pd.Series(0, index=prof.index)))
    repay_score = ((rep * 0.5) + (sr6 * 0.3) + ((1 - delay) * 0.2)) * 10
    repay_score = repay_score.rename('还款能力评分')
    out = pd.DataFrame({'客户编号': df['客户编号'].unique()})
    out = out.set_index('客户编号')
    out = out.join(rr, how='left')
    out = out.join(ratio90, how='left')
    out = out.join(hhi_prod, how='left')
    out = out.join(hhi_age, how='left')
    out = out.join(guarantee, how='left')
    out = out.join(lim_util, how='left')
    out = out.join(repay_score, how='left')
    out = out.reset_index()
    return out

def feature_selection(df_ar_woe, iv_sum):
    """
    基于方差、与坏账标签的相关性和 IV 值进行特征筛选，并剔除
    高相关（共线）特征对，输出建议入模特征列表及相关分析文件。

    Parameters
    ----------
    df_ar_woe : pd.DataFrame
        已经追加 WOE 特征的应收账款明细表，需包含坏账标签字段。
    iv_sum : pd.DataFrame
        各原始特征的 IV 汇总表，可为空。

    Returns
    -------
    list[str]
        建议入模的特征名称列表，同时在本地落地多张特征筛选相关 CSV 文件。
    """
    df = df_ar_woe.copy()
    label = '坏账标签'
    excl = {'发票编号', '客户编号', label}
    num_cols = [c for c in df.columns if c not in excl and pd.api.types.is_numeric_dtype(df[c])]
    var = df[num_cols].var().rename('方差')
    corr = df[num_cols].apply(lambda s: s.corr(df[label])).rename('与坏账相关性')
    iv_map = {}
    if iv_sum is not None and len(iv_sum) > 0:
        for _, r in iv_sum.iterrows():
            iv_map[str(r['特征'])] = float(r['IV值'])
    feats = []
    for c in num_cols:
        base = c[4:] if c.startswith('WOE_') else c
        feats.append({'特征': c, '方差': float(var.get(c, 0)), '与坏账相关性': float(corr.get(c, 0)), 'IV值': float(iv_map.get(base, 0.0))})
    fs = pd.DataFrame(feats)
    fs['是否入选'] = ((fs['IV值'] >= 0.02) | (fs['与坏账相关性'].abs() >= 0.15)) & (fs['方差'] > 0)
    keep = fs[fs['是否入选']].sort_values(['IV值', '与坏账相关性'], ascending=False)['特征'].tolist()
    mat = df[keep].corr().abs()
    pairs = []
    drop = set()
    for i, a in enumerate(keep):
        if a in drop: continue
        for j, b in enumerate(keep):
            if j <= i: continue
            val = float(mat.loc[a, b])
            if val >= 0.95:
                sa = float(fs.loc[fs['特征'] == a, ['IV值', '与坏账相关性']].abs().sum(axis=1).values[0])
                sb = float(fs.loc[fs['特征'] == b, ['IV值', '与坏账相关性']].abs().sum(axis=1).values[0])
                if sa >= sb:
                    drop.add(b)
                else:
                    drop.add(a)
                pairs.append({'特征A': a, '特征B': b, '相关系数': val})
    selected = [c for c in keep if c not in drop]
    pd.DataFrame(pairs).to_csv('高相关特征对表.csv', index=False, encoding='utf-8-sig')
    fs.to_csv('特征筛选结果表.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'特征': selected}).to_csv('特征筛选_建议入模特征.csv', index=False, encoding='utf-8-sig')
    return selected

def train_logistic_bad_debt(df_ar, df_profile):
    """
    使用逻辑回归（优先 sklearn，失败时退化为手写梯度下降）
    训练坏账概率模型，并在发票明细上输出坏账概率和风险等级。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表，需包含逾期信息及各类特征。
    df_profile : pd.DataFrame
        客户画像表，用于补充评分卡和行为特征。

    Returns
    -------
    pd.DataFrame
        仅保留发票编号、客户编号、坏账概率和预测风险等级的结果表。
    """
    df = df_ar.copy()
    df['是否逾期_二值'] = (df['是否逾期'] == '是').astype(int)
    credit_map = {'AAA': 0, 'AA': 2, 'A': 4, 'B': 6, 'C': 8, 'D': 10}
    df = df.merge(
        df_profile[['客户编号', '逾期趋势_近3月', '逾期波动度', '余额集中度', '评分卡风险分']],
        on='客户编号', how='left'
    )
    credit_series = df_profile.set_index('客户编号')['信用等级']
    df['信用等级数值'] = df['客户编号'].map(credit_series).map(credit_map)
    df['坏账标签'] = ((df['是否逾期'] == '是') & (df['逾期天数'] >= 90) & (df['结算状态'] == '未结清')).astype(int)
    desired = ['信用期占用率', '回款比例', '逾期天数', '集采逾期指示',
               '信用等级数值', '发票金额', '剩余应收金额', '距开票天数',
               '是否逾期_二值', '逾期趋势_近3月', '逾期波动度', '余额集中度', '评分卡风险分',
               '信用限额占用率', '逾期90天以上占比', '逾期复发率_近12月', '还款能力评分', '产品类别HHI', '账龄集中度HHI']
    woe_cols = [c for c in df.columns if c.startswith('WOE_')]
    features = [c for c in desired + woe_cols if c in df.columns]
    try:
        sel = pd.read_csv('特征筛选_建议入模特征.csv')
        sel_list = [c for c in sel['特征'].tolist() if c in df.columns]
        if len(sel_list) >= 4:
            features = sel_list
    except Exception:
        pass
    if len(features) < 4:
        features = [c for c in ['信用期占用率', '回款比例', '逾期天数', '剩余应收金额'] if c in df.columns]
    X = df[features].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(X.median())
    y = df['坏账标签'].astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        df['坏账概率'] = float(y.mean())
        df['预测风险等级'] = pd.cut(df['坏账概率'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True).astype(str)
        return df[['发票编号', '客户编号', '坏账概率', '预测风险等级']]
    X_std = (X - X.mean()) / (X.std() + 1e-6)
    try:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
        model.fit(X_std.values, y.values)
        prob = model.predict_proba(X_std.values)[:, 1]
        print("使用sklearn逻辑回归")
    except Exception:
        n, m = X_std.shape
        w = np.zeros(m)
        b = 0.0
        lr = 0.05
        for _ in range(1000):
            z = np.dot(X_std.values, w) + b
            p = 1 / (1 + np.exp(-z))
            grad_w = np.dot(X_std.values.T, (p - y.values)) / n
            grad_b = np.mean(p - y.values)
            w -= lr * grad_w
            b -= lr * grad_b
        z_all = np.dot(X_std.values, w) + b
        prob = 1 / (1 + np.exp(-z_all))
        print("使用梯度下降逻辑回归")
    if isinstance(prob, np.ndarray):
        pass
    else:
        prob = np.array(prob)
    if np.isnan(prob).any() or (np.nanstd(prob) < 1e-8):
        def _norm(series):
            series = pd.to_numeric(series, errors='coerce')
            series = series.fillna(series.median())
            mx, mn = series.max(), series.min()
            if mx == mn:
                return pd.Series(0.5, index=series.index)
            return (series - mn) / (mx - mn)
        s1 = _norm(df.get('逾期天数', pd.Series(0, index=df.index)))
        s2 = _norm(df.get('信用期占用率', pd.Series(0, index=df.index)))
        s3 = 1 - _norm(df.get('回款比例', pd.Series(0, index=df.index)))
        s4 = _norm(df.get('剩余应收金额', pd.Series(0, index=df.index)))
        s5 = _norm(df.get('评分卡风险分', pd.Series(0, index=df.index)))
        s6 = _norm(df.get('逾期趋势_近3月', pd.Series(0, index=df.index)))
        score = (1.2*s1 + 0.8*s2 + 1.0*s3 + 0.7*s4 + 1.0*s5 + 1.0*s6) / 6.7
        prob = 1 / (1 + np.exp(-3*(score - 0.5)))
        print("使用规则化概率回退")
    df['坏账概率'] = np.clip(prob, 0, 1)
    df['坏账概率'] = pd.to_numeric(df['坏账概率'], errors='coerce').fillna(y.mean())
    df['预测风险等级'] = pd.cut(df['坏账概率'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True)
    pos = (y == 1).mean()
    print(f'坏账标记阳性率={pos:.3f}')
    out = df[['发票编号', '客户编号', '坏账概率', '预测风险等级']].copy()
    out['坏账概率'] = out['坏账概率'].round(4)
    out['预测风险等级'] = out['预测风险等级'].astype(str)
    return out

def build_monitoring(df_ar, df_collection, df_month, df_profile):
    """
    构建月度指标监控摘要，包括销售额、回款额、应收余额、逾期余额、
    逾期率及其环比同比、月度 DSO 及其环比同比，以及逾期 Top10 客户信息。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_collection : pd.DataFrame
        回款记录表。
    df_month : pd.DataFrame
        月度 DSO 统计表。
    df_profile : pd.DataFrame
        客户画像表，用于映射客户名称。

    Returns
    -------
    pd.DataFrame
        按月份汇总的监控指标表，用于报表和可视化。
    """
    df_ar['月份'] = pd.to_datetime(df_ar['开票日期']).dt.to_period('M').astype(str)
    df_collection['月份'] = pd.to_datetime(df_collection['回款日期']).dt.to_period('M').astype(str)
    m_sales = df_ar.groupby('月份')['发票金额'].sum().rename('销售额合计')
    m_col = df_collection.groupby('月份')['回款金额'].sum().rename('回款额合计')
    m_balance = df_ar.groupby('月份')['剩余应收金额'].sum().rename('应收余额合计')
    m_overdue = df_ar[df_ar['是否逾期'] == '是'].groupby('月份')['剩余应收金额'].sum().rename('逾期余额合计')
    monitor = pd.concat([m_sales, m_col, m_balance, m_overdue], axis=1).fillna(0)
    monitor['逾期率'] = (monitor['逾期余额合计'] / (monitor['应收余额合计'] + 1e-6))
    dso_month = df_month.groupby('月份')['DSO'].mean().rename('月度DSO')
    monitor = monitor.join(dso_month, how='left')
    monitor = monitor.sort_index()
    monitor['逾期率环比'] = monitor['逾期率'].pct_change()
    monitor['DSO环比'] = monitor['月度DSO'].pct_change()
    monitor['逾期率同比'] = monitor['逾期率'].pct_change(12)
    monitor['DSO同比'] = monitor['月度DSO'].pct_change(12)
    monitor['逾期率三月均值'] = monitor['逾期率'].rolling(3).mean()
    monitor['DSO三月均值'] = monitor['月度DSO'].rolling(3).mean()
    overdue_by_mc = df_ar[df_ar['是否逾期'] == '是'].groupby(['月份', '客户编号'])['剩余应收金额'].sum().reset_index()
    top_map = {}
    for mo, g in overdue_by_mc.groupby('月份'):
        g2 = g.sort_values('剩余应收金额', ascending=False).head(10)
        top_map[mo] = '; '.join([f"{cid}:{amt:.0f}" for cid, amt in zip(g2['客户编号'], g2['剩余应收金额'])])
    monitor['逾期Top10客户明细'] = [top_map.get(mo, '') for mo in monitor.index]
    pairs_map = {}
    for mo, g in overdue_by_mc.groupby('月份'):
        g2 = g.sort_values('剩余应收金额', ascending=False).head(10)
        pairs_map[mo] = list(zip(g2['客户编号'].tolist(), g2['剩余应收金额'].tolist()))
    name_map = df_profile.set_index('客户编号')['客户名称']
    for k in range(1, 11):
        ids_col = []
        amts_col = []
        names_col = []
        for mo in monitor.index:
            pairs = pairs_map.get(mo, [])
            if len(pairs) >= k:
                cid, amt = pairs[k-1]
                ids_col.append(cid)
                amts_col.append(amt)
                names_col.append(name_map.get(cid, ''))
            else:
                ids_col.append('')
                amts_col.append(np.nan)
                names_col.append('')
        monitor[f'Top{k}客户编号'] = ids_col
        monitor[f'Top{k}逾期金额'] = amts_col
        monitor[f'Top{k}客户名称'] = names_col
    amt_cols = ['销售额合计', '回款额合计', '应收余额合计', '逾期余额合计'] + [f'Top{k}逾期金额' for k in range(1, 11)]
    for c in amt_cols:
        monitor[c] = pd.to_numeric(monitor[c], errors='coerce').round(2)
    monitor['Top10逾期金额合计'] = monitor[[f'Top{k}逾期金额' for k in range(1, 11)]].sum(axis=1, skipna=True).round(2)
    def fmt_pct(x):
        if pd.isna(x):
            return ''
        return f"{x*100:.2f}%"
    monitor['逾期率环比'] = monitor['逾期率环比'].apply(fmt_pct)
    monitor['逾期率同比'] = monitor['逾期率同比'].apply(fmt_pct)
    share = monitor['Top10逾期金额合计'] / (monitor['逾期余额合计'] + 1e-6)
    monitor['Top10逾期占比'] = share.apply(fmt_pct)
    return monitor.reset_index().rename(columns={'index': '月份'})

def build_province_top10_detail(df_ar, df_profile):
    """
    构建各省份维度的逾期 Top10 客户明细，包含每月省份逾期余额
    以及 Top10 客户编号、名称和逾期金额及其占比。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_profile : pd.DataFrame
        客户画像表，用于映射省份和客户名称。

    Returns
    -------
    pd.DataFrame
        各省份按月的 Top10 逾期集中度明细表。
    """
    df = df_ar[['发票编号', '客户编号', '剩余应收金额', '是否逾期', '开票日期']].copy()
    df['月份'] = pd.to_datetime(df['开票日期']).dt.to_period('M').astype(str)
    province_map = df_profile.set_index('客户编号')['省份']
    name_map = df_profile.set_index('客户编号')['客户名称']
    df['省份'] = df['客户编号'].map(province_map)
    df['客户名称'] = df['客户编号'].map(name_map)
    df_over = df[df['是否逾期'] == '是']
    total = df_over.groupby(['月份', '省份'])['剩余应收金额'].sum().rename('省份逾期余额合计')
    pairs_map = {}
    for (mo, prov), g in df_over.groupby(['月份', '省份']):
        g2 = g.sort_values('剩余应收金额', ascending=False).head(10)
        pairs_map[(mo, prov)] = list(zip(g2['客户编号'].tolist(), g2['客户名称'].tolist(), g2['剩余应收金额'].tolist()))
    prov = total.reset_index().set_index(['月份', '省份']).sort_index()
    for k in range(1, 11):
        ids_col, names_col, amts_col = [], [], []
        for idx in prov.index:
            pairs = pairs_map.get(idx, [])
            if len(pairs) >= k:
                cid, cname, amt = pairs[k-1]
                ids_col.append(cid)
                names_col.append(cname)
                amts_col.append(amt)
            else:
                ids_col.append('')
                names_col.append('')
                amts_col.append(np.nan)
        prov[f'Top{k}客户编号'] = ids_col
        prov[f'Top{k}客户名称'] = names_col
        prov[f'Top{k}逾期金额'] = amts_col
    amt_cols = ['省份逾期余额合计'] + [f'Top{k}逾期金额' for k in range(1, 11)]
    for c in amt_cols:
        prov[c] = pd.to_numeric(prov[c], errors='coerce').round(2)
    prov['Top10逾期金额合计'] = prov[[f'Top{k}逾期金额' for k in range(1, 11)]].sum(axis=1, skipna=True).round(2)
    def fmt_pct(x):
        if pd.isna(x):
            return ''
        return f"{x*100:.2f}%"
    share = prov['Top10逾期金额合计'] / (prov['省份逾期余额合计'] + 1e-6)
    prov['Top10逾期占比'] = share.apply(fmt_pct)
    return prov.reset_index()

def build_region_top10_detail(df_ar, df_profile):
    """
    构建区域维度的逾期 Top10 客户明细，统计每月各区域的逾期余额、
    Top10 客户逾期金额及其集中度，并计算 Top10 之外的逾期金额占比。

    Parameters
    ----------
    df_ar : pd.DataFrame
        应收账款明细表。
    df_profile : pd.DataFrame
        客户画像表，用于映射区域和客户名称。

    Returns
    -------
    pd.DataFrame
        各区域按月的 Top10 逾期集中度明细表。
    """
    df = df_ar[['发票编号', '客户编号', '剩余应收金额', '是否逾期', '开票日期']].copy()
    df['月份'] = pd.to_datetime(df['开票日期']).dt.to_period('M').astype(str)
    region_map = df_profile.set_index('客户编号')['区域']
    name_map = df_profile.set_index('客户编号')['客户名称']
    df['区域'] = df['客户编号'].map(region_map)
    df['客户名称'] = df['客户编号'].map(name_map)
    df_over = df[df['是否逾期'] == '是']
    total = df_over.groupby(['月份', '区域'])['剩余应收金额'].sum().rename('区域逾期余额合计')
    pairs_map = {}
    for (mo, reg), g in df_over.groupby(['月份', '区域']):
        g2 = g.sort_values('剩余应收金额', ascending=False).head(10)
        pairs_map[(mo, reg)] = list(zip(g2['客户编号'].tolist(), g2['客户名称'].tolist(), g2['剩余应收金额'].tolist()))
    reg = total.reset_index().set_index(['月份', '区域']).sort_index()
    for k in range(1, 11):
        ids_col, names_col, amts_col = [], [], []
        for idx in reg.index:
            pairs = pairs_map.get(idx, [])
            if len(pairs) >= k:
                cid, cname, amt = pairs[k-1]
                ids_col.append(cid)
                names_col.append(cname)
                amts_col.append(amt)
            else:
                ids_col.append('')
                names_col.append('')
                amts_col.append(np.nan)
        reg[f'Top{k}客户编号'] = ids_col
        reg[f'Top{k}客户名称'] = names_col
        reg[f'Top{k}逾期金额'] = amts_col
    amt_cols = ['区域逾期余额合计'] + [f'Top{k}逾期金额' for k in range(1, 11)]
    for c in amt_cols:
        reg[c] = pd.to_numeric(reg[c], errors='coerce').round(2)
    reg['Top10逾期金额合计'] = reg[[f'Top{k}逾期金额' for k in range(1, 11)]].sum(axis=1, skipna=True).round(2)
    def fmt_pct(x):
        if pd.isna(x):
            return ''
        return f"{x*100:.2f}%"
    share = reg['Top10逾期金额合计'] / (reg['区域逾期余额合计'] + 1e-6)
    reg['Top10逾期占比'] = share.apply(fmt_pct)
    reg['Top10之外逾期金额合计'] = (reg['区域逾期余额合计'] - reg['Top10逾期金额合计']).round(2)
    reg['Top10之外逾期占比'] = ((reg['Top10之外逾期金额合计'] / (reg['区域逾期余额合计'] + 1e-6)).apply(lambda x: '' if pd.isna(x) else f"{x*100:.2f}%"))
    return reg.reset_index()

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
    bin_str = [str(v) for v in bin_index]
    map_df = pd.DataFrame({
        '分箱': bin_str,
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

def add_woe_features(df):
    """
    针对一组核心连续/离散特征进行自动分箱，计算 WOE 与 IV，
    生成对应的 WOE 特征列，并返回 IV 汇总与分箱明细。

    Parameters
    ----------
    df : pd.DataFrame
        应收账款明细表，至少包含坏账标签及若干数值/类别特征。

    Returns
    -------
    tuple
        (df_with_woe, iv_summary, woe_detail)
        df_with_woe 为追加了 WOE_ 前缀字段的明细表；
        iv_summary 为每个特征的 IV 汇总；
        woe_detail 为每个分箱的统计明细。
    """
    df = df.copy()
    df['坏账标签'] = ((df['是否逾期'] == '是') & (df['逾期天数'] >= 90) & (df['结算状态'] == '未结清')).astype(int)
    feat_list = ['信用期占用率', '回款比例', '逾期天数', '剩余应收金额', '发票金额', '距开票天数', '逾期趋势_近3月',
                 '信用限额占用率', '逾期90天以上占比', '逾期复发率_近12月', '还款能力评分', '产品类别HHI', '账龄集中度HHI']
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

def label_customer_value(df_profile):
    """
    基于客户年度订单金额和平均回款延迟天数构建客户价值评分，
    并划分为“核心客户/普通客户/边缘客户”三个等级。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像表，需包含年度订单金额和平均回款延迟天数等字段。

    Returns
    -------
    pd.DataFrame
        在画像表上追加“客户价值得分”“客户价值标签”字段。
    """
    def norm(series):
        series = series.fillna(series.median())
        if series.max() == series.min(): return pd.Series(0.5, index=series.index)
        return (series - series.min()) / (series.max() - series.min())
    df_profile['客户价值得分'] = (
        norm(df_profile.get('年度订单金额', pd.Series(0, index=df_profile.index))) * 0.6 +
        (1 - norm(df_profile.get('平均回款延迟天数', pd.Series(60, index=df_profile.index)).fillna(60))) * 0.4
    ) * 10
    def classify_value(score):
        if score > 7: return '核心客户'
        if score > 4: return '普通客户'
        return '边缘客户'
    df_profile['客户价值标签'] = df_profile['客户价值得分'].apply(classify_value)
    return df_profile

def build_features_from_raw():
    df_ar, df_collection, df_customer, df_month, df_quarter = load_data()
    df_ar = engineer_invoice_features(df_ar)
    df_ar = derive_binning_features(df_ar)
    df_ar = derive_polynomial_features(df_ar)
    df_profile = aggregate_customer_features(df_ar, df_collection, df_customer)
    df_profile = join_dso_and_t12(df_profile, df_ar, df_collection, df_month, df_quarter)
    df_pro = derive_professional_features(df_ar, df_collection)
    df_profile = df_profile.merge(df_pro, on='客户编号', how='left')
    df_tfidf = derive_tfidf_features(df_ar)
    df_profile = df_profile.merge(df_tfidf, on='客户编号', how='left')
    df_group = derive_group_features(df_profile)
    df_profile = df_profile.merge(df_group, on='客户编号', how='left')
    tsf = derive_time_series_features(df_ar, df_collection, window=6)
    df_profile = df_profile.merge(tsf, on='客户编号', how='left')
    invc = derive_invoice_concentration_features(df_ar)
    df_profile = df_profile.merge(invc, on='客户编号', how='left')
    df_loan = derive_loan_risk_features(df_ar, df_profile)
    df_profile = df_profile.merge(df_loan, on='客户编号', how='left')
    df_profile, _industry_summary = derive_industry_risk_features(df_profile)
    df_profile = build_basic_risk_model(df_profile)
    df_profile = build_advanced_risk_model(df_profile)
    df_profile = label_customer_value(df_profile)
    df_profile = build_rfa_segmentation(df_profile, df_collection)
    df_profile = classify_overdue_cause(df_profile)
    df_profile = build_scorecard(df_profile)
    df_profile = build_rfa_score(df_profile)
    df_ar_final = df_ar.merge(
        df_profile[['客户编号', '风险等级', '风险等级_基础', '最终风险分', '风险总分_基础',
                    '逾期趋势_近3月', '行为风险分', '客户价值标签', '评分卡风险等级',
                    '行业风险等级', '行业DSO中位数', '行业逾期率均值',
                    'RFA风险分', 'R评分', 'F评分', 'A评分',
                    '信用限额占用率', '逾期90天以上占比', '逾期复发率_近12月', '还款能力评分', '产品类别HHI', '账龄集中度HHI']],
        on='客户编号', how='left'
    )
    return df_ar_final, df_profile

def derive_industry_risk_features(df_profile):
    """
    按行业维度汇总客户 DSO 中位数、逾期率均值及客户数量，基于
    DSO 中位数对行业划分风险等级，并回写到客户画像。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像表，需包含行业、客户DSO天数和逾期占比等字段。

    Returns
    -------
    tuple
        (df_with_industry_risk, summary_df)
        df_with_industry_risk 为带行业风险等级的画像表，
        summary_df 为行业层面的统计汇总。
    """
    df = df_profile.copy()
    if '行业' not in df.columns:
        return df, pd.DataFrame(columns=['行业', '行业DSO中位数', '行业逾期率均值', '行业客户数', '行业风险等级'])
    dso_med = df.groupby('行业')['客户DSO天数'].median().rename('行业DSO中位数')
    over_mean = df.groupby('行业')['逾期占比'].mean().rename('行业逾期率均值')
    cnt = df.groupby('行业')['客户编号'].nunique().rename('行业客户数')
    summ = pd.concat([dso_med, over_mean, cnt], axis=1).reset_index()
    q1 = float(summ['行业DSO中位数'].quantile(0.33)) if len(summ) > 0 else 0.0
    q2 = float(summ['行业DSO中位数'].quantile(0.66)) if len(summ) > 0 else 0.0
    def lvl(v):
        if pd.isna(v):
            return '未知'
        return '低风险行业' if v <= q1 else ('中风险行业' if v <= q2 else '高风险行业')
    summ['行业风险等级'] = summ['行业DSO中位数'].apply(lvl)
    m_lvl = summ.set_index('行业')['行业风险等级'].to_dict()
    m_dso = summ.set_index('行业')['行业DSO中位数'].to_dict()
    m_over = summ.set_index('行业')['行业逾期率均值'].to_dict()
    df['行业风险等级'] = df['行业'].map(m_lvl)
    df['行业DSO中位数'] = df['行业'].map(m_dso)
    df['行业逾期率均值'] = df['行业'].map(m_over)
    return df, summ

def build_rfa_score(df_profile):
    """
    基于客户最大逾期天数(R)、逾期频率(F)、逾期占比(A)构造 RFA 风险分，
    并给出分档后的 RFA 风险等级。

    Parameters
    ----------
    df_profile : pd.DataFrame
        客户画像表，需包含最大逾期天数、逾期频率和逾期占比等字段。

    Returns
    -------
    pd.DataFrame
        在画像表上追加 R/F/A 三个维度的评分、RFA 总分及 RFA 风险等级。
    """
    df = df_profile.copy()
    r = pd.to_numeric(df.get('最大逾期天数', pd.Series(0, index=df.index)), errors='coerce').fillna(0)
    f = pd.to_numeric(df.get('逾期频率', pd.Series(0, index=df.index)), errors='coerce').fillna(0).clip(0, 1)
    a = pd.to_numeric(df.get('逾期占比', pd.Series(0, index=df.index)), errors='coerce').fillna(0).clip(0, 1)
    r_score = 100.0 / (1.0 + np.exp(-(r - 60.0) / 20.0))
    f_score = 100.0 * np.sqrt(f)
    a_score = 100.0 * np.power(a, 0.7)
    w = np.array([0.35, 0.25, 0.4])
    total = w[0] * r_score + w[1] * f_score + w[2] * a_score
    q1 = float(pd.Series(total).quantile(0.25))
    q2 = float(pd.Series(total).quantile(0.5))
    q3 = float(pd.Series(total).quantile(0.75))
    def rk(v):
        if v <= q1: return '低风险'
        if v <= q2: return '中风险'
        if v <= q3: return '高风险'
        return '极高风险'
    df['R评分'] = r_score
    df['F评分'] = f_score
    df['A评分'] = a_score
    df['RFA风险分'] = total
    df['RFA风险等级'] = pd.Series(total).apply(rk).astype(str)
    return df

def main():
    print("开始执行整合版特征工程模块...")
    df_ar, df_collection, df_customer, df_month, df_quarter = load_data()
    df_ar = engineer_invoice_features(df_ar)
    df_ar = derive_binning_features(df_ar)
    df_ar = derive_polynomial_features(df_ar)
    df_profile = aggregate_customer_features(df_ar, df_collection, df_customer)
    df_profile = join_dso_and_t12(df_profile, df_ar, df_collection, df_month, df_quarter)
    df_pro = derive_professional_features(df_ar, df_collection)
    df_profile = df_profile.merge(df_pro, on='客户编号', how='left')
    df_tfidf = derive_tfidf_features(df_ar)
    df_profile = df_profile.merge(df_tfidf, on='客户编号', how='left')
    df_group = derive_group_features(df_profile)
    df_profile = df_profile.merge(df_group, on='客户编号', how='left')
    tsf = derive_time_series_features(df_ar, df_collection, window=6)
    df_profile = df_profile.merge(tsf, on='客户编号', how='left')
    invc = derive_invoice_concentration_features(df_ar)
    df_profile = df_profile.merge(invc, on='客户编号', how='left')
    df_loan = derive_loan_risk_features(df_ar, df_profile)
    df_profile = df_profile.merge(df_loan, on='客户编号', how='left')
    df_profile, industry_summary = derive_industry_risk_features(df_profile)
    df_profile = build_basic_risk_model(df_profile)
    df_profile = build_advanced_risk_model(df_profile)
    df_profile = label_customer_value(df_profile)
    df_profile = build_rfa_segmentation(df_profile, df_collection)
    df_profile = classify_overdue_cause(df_profile)
    df_profile = build_scorecard(df_profile)
    df_profile = build_rfa_score(df_profile)
    df_ar_final = df_ar.merge(
        df_profile[['客户编号', '风险等级', '风险等级_基础', '最终风险分', '风险总分_基础',
                    '逾期趋势_近3月', '行为风险分', '客户价值标签', '评分卡风险等级',
                    '行业风险等级', '行业DSO中位数', '行业逾期率均值',
                    'RFA风险分', 'R评分', 'F评分', 'A评分',
                    '信用限额占用率', '逾期90天以上占比', '逾期复发率_近12月', '还款能力评分', '产品类别HHI', '账龄集中度HHI']],
        on='客户编号', how='left'
    )
    # 不输出中间CSV，保持内存态用于下游建模与可视化
    print("整合版特征工程完成（内存态），不生成中间表。")
    print(f"客户特征列数：{len(df_profile.columns)}")
    print("\n风险等级分布：")
    print(df_profile['风险等级'].value_counts())
    print("\n高风险客户 Top 5:")
    print(df_profile.nlargest(5, '最终风险分')[['客户编号', '客户名称', '最终风险分', '风险等级']])
    print("\n评分卡极高风险客户 Top 5:")
    print(df_profile[df_profile['评分卡风险等级'] == '极高风险'][['客户编号', '客户名称', '评分卡风险分']].nlargest(5, '评分卡风险分'))

if __name__ == "__main__":
    main()
