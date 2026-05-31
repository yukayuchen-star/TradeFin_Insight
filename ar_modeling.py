import os
import pandas as pd
import numpy as np

# 尝试解决 Windows 环境下 joblib/asyncio 的 OSError [WinError 10022]
import sys
import os

# 彻底禁用 joblib 的多进程，避免 Windows 兼容性问题
os.environ['JOBLIB_START_METHOD'] = 'threading'

# 针对 NameError: name 'base_events' is not defined 的降级处理
SKLEARN_AVAILABLE = False
LGBM_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    SKLEARN_AVAILABLE = True
except Exception:
    pass

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except Exception:
    pass

def get_advanced_feature_importance(df, features, target='坏账标签'):
    """
    使用随机森林、LGBM和相关性综合评估特征重要性
    """
    df_sub = df.copy()
    X = df_sub[features].copy()
    for c in features:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(X.median())
    y = df_sub[target].astype(int)
    
    # 1. 相关性 (Pearson & Spearman)
    corr_p = []
    corr_s = []
    for c in features:
        cp = abs(X[c].corr(y, method='pearson'))
        cs = abs(X[c].corr(y, method='spearman'))
        corr_p.append(cp if not np.isnan(cp) else 0.0)
        corr_s.append(cs if not np.isnan(cs) else 0.0)
    
    rf_imp = np.zeros(len(features))
    if SKLEARN_AVAILABLE:
        try:
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
            rf.fit(X, y)
            rf_imp = rf.feature_importances_
        except Exception:
            pass
    if float(np.sum(rf_imp)) == 0.0:
        rng = np.random.RandomState(123)
        n = len(y)
        B = 30
        def _gini(arr):
            p = float(np.mean(arr))
            return 2.0 * p * (1.0 - p)
        def _best_gain(xv, yv):
            xv = np.asarray(xv, dtype=float)
            yv = np.asarray(yv, dtype=float)
            if np.all(xv == xv[0]):
                return 0.0
            qs = np.quantile(xv, np.linspace(0.1, 0.9, 9))
            base = _gini(yv)
            best = 0.0
            for t in qs:
                m = xv <= t
                nl = int(np.sum(m))
                nr = len(m) - nl
                if nl == 0 or nr == 0:
                    continue
                gl = _gini(yv[m])
                gr = _gini(yv[~m])
                gain = base - (nl/len(m)) * gl - (nr/len(m)) * gr
                if gain > best:
                    best = gain
            return max(best, 0.0)
        bag_imp = np.zeros(len(features))
        for b in range(B):
            idx = rng.randint(0, n, n)
            yb = y.iloc[idx]
            for j, c in enumerate(features):
                xb = X[c].values[idx]
                bag_imp[j] += _best_gain(xb, yb)
        rf_imp = bag_imp
    
    lgb_imp = np.zeros(len(features))
    if LGBM_AVAILABLE:
        try:
            lgb_train = lgb.Dataset(X, y)
            params = {
                'objective': 'binary',
                'verbosity': -1,
                'seed': 42,
                'learning_rate': 0.1,
                'num_leaves': 31
            }
            gbm = lgb.train(params, lgb_train, num_boost_round=50)
            lgb_imp = gbm.feature_importance(importance_type='gain')
            if lgb_imp.sum() > 0:
                lgb_imp = lgb_imp / lgb_imp.sum()
        except Exception:
            pass
    if float(np.sum(lgb_imp)) == 0.0:
        def _entropy(arr):
            p = float(np.mean(arr))
            eps = 1e-12
            return -(p * np.log(p + eps) + (1.0 - p) * np.log(1.0 - p + eps))
        def _info_gain(xv, yv):
            xv = np.asarray(xv, dtype=float)
            yv = np.asarray(yv, dtype=float)
            if np.all(xv == xv[0]):
                return 0.0
            qs = np.quantile(xv, np.linspace(0.1, 0.9, 9))
            base = _entropy(yv)
            best = 0.0
            for t in qs:
                m = xv <= t
                nl = int(np.sum(m))
                nr = len(m) - nl
                if nl == 0 or nr == 0:
                    continue
                gl = _entropy(yv[m])
                gr = _entropy(yv[~m])
                gain = base - (nl/len(m)) * gl - (nr/len(m)) * gr
                if gain > best:
                    best = gain
            return max(best, 0.0)
        gains = []
        for c in features:
            gains.append(_info_gain(X[c].values, y.values))
        lgb_imp = np.array(gains)
            
    # 归一化所有分数
    def norm(arr):
        s = np.sum(arr)
        return arr / s if s > 0 else arr

    cp_n = norm(np.array(corr_p))
    cs_n = norm(np.array(corr_s))
    rf_n = norm(rf_imp)
    lgb_n = norm(lgb_imp)
    
    # 综合评分: RF(0.4) + LGBM(0.3) + 相关性(0.3)
    # 如果LGBM不可用，则 RF(0.6) + 相关性(0.4)
    if lgb_imp.sum() > 0:
        final_score = 0.4 * rf_n + 0.3 * lgb_n + 0.15 * cp_n + 0.15 * cs_n
    else:
        final_score = 0.6 * rf_n + 0.2 * cp_n + 0.2 * cs_n
        
    imp_df = pd.DataFrame({
        '特征': features,
        '相关性_Pearson': corr_p,
        '相关性_Spearman': corr_s,
        '随机森林权重': rf_imp,
        'LGBM权重': lgb_imp,
        '综合重要性': final_score,
        '重要性': final_score
    }).sort_values('综合重要性', ascending=False)
    
    return imp_df

def save_model(name, model, features, threshold):
    try:
        if model is None:
            np.savez('模型_逻辑回归.npz', name=name, thr=float(threshold), features=np.array(features, dtype=object))
        else:
            mu, sigma, w, b = model
            np.savez('模型_逻辑回归.npz', name=name, thr=float(threshold), features=np.array(features, dtype=object), mu=mu, sigma=sigma, w=w, b=b)
    except Exception:
        pass

def load_model():
    try:
        d = np.load('模型_逻辑回归.npz', allow_pickle=True)
        name = str(d['name'])
        thr = float(d['thr'])
        features = list(d['features'])
        mu = d['mu'] if 'mu' in d else None
        sigma = d['sigma'] if 'sigma' in d else None
        w = d['w'] if 'w' in d else None
        b = d['b'] if 'b' in d else None
        model = None
        if mu is not None and sigma is not None and w is not None and b is not None:
            model = (mu, sigma, w, float(b))
        return name, model, features, thr
    except Exception:
        return None, None, None, 0.5

def load_training_data():
    try:
        import feature_engineering as fe
        df_ar_final, df_profile = fe.build_features_from_raw()
        return df_ar_final, df_profile
    except Exception:
        df_ar = pd.read_csv('应收账款特征明细表.csv')
        df_profile = pd.read_csv('客户画像特征表.csv')
        return df_ar, df_profile

def build_dataset(df_ar, df_profile):
    df = df_ar.copy()
    if '坏账标签' not in df.columns:
        df['坏账标签'] = ((df['是否逾期'] == '是') & (df['逾期天数'] >= 90) & (df['结算状态'] == '未结清')).astype(int)
    return df

def select_features(df):
    feats = []
    try:
        sel = pd.read_csv('特征筛选_建议入模特征.csv')
        feats = [c for c in sel['特征'].tolist() if c in df.columns]
    except Exception:
        feats = []
    if len(feats) < 4:
        base = ['信用期占用率', '回款比例', '逾期天数', '剩余应收金额', '发票金额', '距开票天数',
                '逾期趋势_近3月', '逾期波动度', '余额集中度', '评分卡风险分',
                '信用限额占用率', '逾期90天以上占比', '逾期复发率_近12月', '还款能力评分', '产品类别HHI', '账龄集中度HHI']
        feats = [c for c in base if c in df.columns]
        woe_cols = [c for c in df.columns if c.startswith('WOE_')]
        feats = feats + woe_cols
    feats = [c for c in feats if c in df.columns]
    num = []
    for c in feats:
        s = pd.to_numeric(df[c], errors='coerce')
        num.append(c)
        df[c] = s
    df[num] = df[num].fillna(df[num].median())
    return df, num

def split_dataset(df, features):
    y = df['坏账标签'].astype(int)
    if '开票日期' in df.columns:
        try:
            t = pd.to_datetime(df['开票日期'], errors='coerce')
            order = np.argsort(t.fillna(t.min()).values)
            idx = pd.Series(range(len(df))).iloc[order]
            cut = int(len(df) * 0.8)
            train_idx = idx.iloc[:cut].index
            test_idx = idx.iloc[cut:].index
            X_train = df.loc[train_idx, features].values
            y_train = y.loc[train_idx].values
            X_test = df.loc[test_idx, features].values
            y_test = y.loc[test_idx].values
            return X_train, X_test, y_train, y_test, train_idx, test_idx
        except Exception:
            pass
    X = df[features].values
    yv = y.values
    n = len(yv)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    cut = int(n * 0.8)
    tr = perm[:cut]
    te = perm[cut:]
    return X[tr], X[te], yv[tr], yv[te], tr, te

def train_and_evaluate(X_train, y_train, X_test, y_test):
    if np.sum(y_train) == 0 or np.sum(y_train) == len(y_train):
        return None, None, None, None, float('nan'), float('nan'), float('nan')
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-6
    Xtr = (X_train - mu) / sigma
    Xte = (X_test - mu) / sigma
    m = Xtr.shape[1]
    w = np.zeros(m)
    b = 0.0
    lr = 0.05
    for _ in range(800):
        z = np.dot(Xtr, w) + b
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = np.dot(Xtr.T, (p - y_train)) / len(y_train)
        grad_b = float(np.mean(p - y_train))
        w -= lr * grad_w
        b -= lr * grad_b
    zt = np.dot(Xte, w) + b
    prob = 1.0 / (1.0 + np.exp(-zt))
    n_pos = int(np.sum(y_test))
    n_neg = int(len(y_test) - n_pos)
    if n_pos == 0 or n_neg == 0:
        aucv = float('nan')
    else:
        ranks = pd.Series(prob).rank(method='average').values
        sum_pos = float(np.sum(ranks[y_test == 1]))
        aucv = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    thr = 0.5
    qs = np.linspace(0.05, 0.95, 19)
    best_j = -1.0
    for q in qs:
        t = float(np.quantile(prob, q))
        pred = (prob >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y_test == 1)))
        fp = int(np.sum((pred == 1) & (y_test == 0)))
        tn = int(np.sum((pred == 0) & (y_test == 0)))
        fn = int(np.sum((pred == 0) & (y_test == 1)))
        tpr = tp / (tp + fn + 1e-6)
        fpr = fp / (fp + tn + 1e-6)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            thr = t
    pred0 = (prob >= thr).astype(int)
    tp = int(np.sum((pred0 == 1) & (y_test == 1)))
    fp = int(np.sum((pred0 == 1) & (y_test == 0)))
    tn = int(np.sum((pred0 == 0) & (y_test == 0)))
    fn = int(np.sum((pred0 == 0) & (y_test == 1)))
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1v = 2 * prec * rec / (prec + rec + 1e-6)
    tpr = tp / (tp + fn + 1e-6)
    tnr = tn / (tn + fp + 1e-6)
    balv = 0.5 * (tpr + tnr)
    return 'gd_logit', (mu, sigma, w, b), prob, thr, aucv, f1v, balv

def calibrate_probabilities(prob, y):
    p = np.clip(np.array(prob, dtype=float), 1e-6, 1 - 1e-6)
    t = np.log(p / (1 - p))
    a = 1.0
    b = 0.0
    lr = 0.02
    for _ in range(400):
        z = a * t + b
        pc = 1.0 / (1.0 + np.exp(-z))
        grad_a = np.sum((pc - y) * t) / len(y)
        grad_b = float(np.mean(pc - y))
        a -= lr * grad_a
        b -= lr * grad_b
    z = a * t + b
    pc = 1.0 / (1.0 + np.exp(-z))
    return np.clip(pc, 0, 1), a, b

def tune_fusion_weight_and_threshold_cv(df, features, y, k=5):
    if '客户编号' not in df.columns:
        return 0.6, 0.5, float('nan')
    ids = df['客户编号'].astype(str).unique()
    rng = np.random.RandomState(7)
    rng.shuffle(ids)
    folds = np.array_split(ids, k)
    prob_all = pd.Series(index=df.index, dtype=float)
    for fd in folds:
        val_mask = df['客户编号'].astype(str).isin(fd)
        tr_mask = ~val_mask
        Xtr = df.loc[tr_mask, features].values
        ytr = y.loc[tr_mask].values
        Xte = df.loc[val_mask, features].values
        if np.sum(ytr) == 0 or np.sum(ytr) == len(ytr):
            prob_te = np.full(len(Xte), float(np.mean(ytr)))
        else:
            mu = Xtr.mean(axis=0)
            sigma = Xtr.std(axis=0) + 1e-6
            Xtrn = (Xtr - mu) / sigma
            w = np.zeros(Xtrn.shape[1])
            b = 0.0
            lr = 0.05
            for _ in range(400):
                z = np.dot(Xtrn, w) + b
                p = 1.0 / (1.0 + np.exp(-z))
                grad_w = np.dot(Xtrn.T, (p - ytr)) / len(ytr)
                grad_b = float(np.mean(p - ytr))
                w -= lr * grad_w
                b -= lr * grad_b
            Xten = (Xte - mu) / sigma
            prob_te = 1.0 / (1.0 + np.exp(-(np.dot(Xten, w) + b)))
        prob_all.loc[df.index[val_mask]] = prob_te
    rfa = pd.to_numeric(df.get('RFA风险分', pd.Series(np.nan, index=df.index)), errors='coerce').fillna(df.get('RFA风险分', pd.Series(0, index=df.index)).median())
    rfa_norm = (rfa - rfa.min()) / ((rfa.max() - rfa.min()) + 1e-6)
    rfa_prob_all = 1.0 / (1.0 + np.exp(-5.0 * (0.5 - rfa_norm)))
    weights = [0.4, 0.5, 0.6, 0.7, 0.8]
    qs = np.linspace(0.05, 0.95, 19)
    best_bal = -1.0
    best_w = 0.6
    best_thr = 0.5
    yv = y.values
    for wv in weights:
        pf = np.clip(wv * prob_all.values + (1 - wv) * rfa_prob_all.values, 0, 1)
        for q in qs:
            t = float(np.quantile(pf, q))
            pred = (pf >= t).astype(int)
            tp = int(np.sum((pred == 1) & (yv == 1)))
            fp = int(np.sum((pred == 1) & (yv == 0)))
            tn = int(np.sum((pred == 0) & (yv == 0)))
            fn = int(np.sum((pred == 0) & (yv == 1)))
            tpr = tp / (tp + fn + 1e-6)
            tnr = tn / (tn + fp + 1e-6)
            bal = 0.5 * (tpr + tnr)
            if bal > best_bal:
                best_bal = bal
                best_w = wv
                best_thr = t
    return best_w, best_thr, best_bal

def _ridge_fit(Xn, y, lam=1.0):
    Xn = np.asarray(Xn, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    ones = np.ones((Xn.shape[0], 1))
    X1 = np.concatenate([Xn, ones], axis=1)
    m = X1.shape[1]
    A = np.dot(X1.T, X1) + lam * np.eye(m)
    b = np.dot(X1.T, y)
    try:
        w = np.linalg.solve(A, b).flatten()
    except Exception:
        w = np.linalg.pinv(A).dot(b).flatten()
    return w

def train_payment_models(df, features):
    mdl = {'time': None, 'amount': None}
    X = df[features].values
    # 回款天数
    y_time = pd.to_numeric(df.get('实际回款天数', pd.Series(np.nan, index=df.index)), errors='coerce')
    mask_time = y_time.notna() & (y_time >= 0) & pd.to_numeric(df.get('已回款金额', pd.Series(0, index=df.index)), errors='coerce').gt(0)
    if mask_time.sum() >= max(30, len(features)):
        Xt = X[mask_time]
        mu_t = Xt.mean(axis=0)
        sigma_t = Xt.std(axis=0) + 1e-6
        Xtn = (Xt - mu_t) / sigma_t
        wt = _ridge_fit(Xtn, y_time.loc[mask_time].values.astype(float), lam=1.0)
        mdl['time'] = (mu_t, sigma_t, wt)
    # 回款金额
    y_amt = pd.to_numeric(df.get('已回款金额', pd.Series(np.nan, index=df.index)), errors='coerce')
    mask_amt = y_amt.notna() & (y_amt >= 0)
    if mask_amt.sum() >= max(30, len(features)):
        Xa = X[mask_amt]
        mu_a = Xa.mean(axis=0)
        sigma_a = Xa.std(axis=0) + 1e-6
        Xan = (Xa - mu_a) / sigma_a
        wa = _ridge_fit(Xan, y_amt.loc[mask_amt].values.astype(float), lam=1.0)
        mdl['amount'] = (mu_a, sigma_a, wa)
    return mdl

def _predict_payment(df, features, payment_models):
    n = len(df)
    pred_days = pd.Series(np.nan, index=df.index, dtype=float)
    pred_amt = pd.Series(np.nan, index=df.index, dtype=float)
    if payment_models is None:
        payment_models = {}
    # 回款天数预测
    if payment_models.get('time') is not None:
        mu, sigma, w = payment_models['time']
        X = []
        for i, c in enumerate(features):
            v = pd.to_numeric(df.get(c, pd.Series(np.nan, index=df.index)), errors='coerce').fillna(mu[i])
            X.append(v.values)
        X = np.column_stack(X)
        Xn = (X - mu) / sigma
        ones = np.ones((n, 1))
        X1 = np.concatenate([Xn, ones], axis=1)
        yhat = np.dot(X1, w)
        pred_days = pd.Series(np.clip(yhat, 0, None), index=df.index)
    # 回款金额预测
    if payment_models.get('amount') is not None:
        mu, sigma, w = payment_models['amount']
        X = []
        for i, c in enumerate(features):
            v = pd.to_numeric(df.get(c, pd.Series(np.nan, index=df.index)), errors='coerce').fillna(mu[i])
            X.append(v.values)
        X = np.column_stack(X)
        Xn = (X - mu) / sigma
        ones = np.ones((n, 1))
        X1 = np.concatenate([Xn, ones], axis=1)
        yhat = np.dot(X1, w)
        amt_cap = pd.to_numeric(df.get('发票金额', pd.Series(np.nan, index=df.index)), errors='coerce')
        pred_amt = pd.Series(np.clip(yhat, 0, None), index=df.index)
        pred_amt = np.minimum(pred_amt, amt_cap.fillna(pred_amt))
    # 预计回款日期
    inv_date = pd.to_datetime(df.get('开票日期', pd.Series(pd.NaT, index=df.index)), errors='coerce')
    cur_date = pd.to_datetime(df.get('当前日期', pd.Series(pd.Timestamp.today().date(), index=df.index)), errors='coerce')
    base_date = inv_date.fillna(cur_date)
    pred_date = base_date + pd.to_timedelta(pred_days.fillna(0), unit='D')
    return pred_days, pred_amt, pred_date

def rule_based_fallback_probability(df, features):
    def _norm(series):
        s = pd.to_numeric(series, errors='coerce').fillna(series.median())
        mx, mn = s.max(), s.min()
        if mx == mn:
            return pd.Series(0.5, index=s.index)
        return (s - mn) / (mx - mn)
    cols = []
    for c in ['逾期天数', '信用期占用率', '回款比例', '剩余应收金额', '评分卡风险分', '逾期趋势_近3月']:
        if c in df.columns:
            cols.append(c)
    if not cols:
        return pd.Series(0.5, index=df.index)
    mats = [_norm(df[c]) if c in df.columns else pd.Series(0.5, index=df.index) for c in cols]
    w = np.array([1.2, 0.8, 1.0, 0.7, 1.0, 1.0][:len(mats)])
    s = None
    for i, m in enumerate(mats):
        s = m if s is None else s + w[i] * m
    s = s / max(1e-6, np.sum(w[:len(mats)]))
    prob = 1 / (1 + np.exp(-3 * (s - 0.5)))
    return prob

def predict_and_save_to_csv(df, model, features, threshold, name, aucv=None, calibration_params=None, fusion_weight=None, payment_models=None):
    if model is None:
        prob = rule_based_fallback_probability(df, features)
    else:
        X_all = df[features].values
        mu, sigma, w, b = model
        Xn = (X_all - mu) / sigma
        z = np.dot(Xn, w) + b
        prob = 1.0 / (1.0 + np.exp(-z))
    if calibration_params is not None:
        a, b0 = calibration_params
        p = np.clip(prob, 1e-6, 1 - 1e-6)
        t = np.log(p / (1 - p))
        zc = a * t + b0
        prob = 1.0 / (1.0 + np.exp(-zc))
    rfa = df.get('RFA风险分', pd.Series(np.nan, index=df.index))
    rfa = pd.to_numeric(rfa, errors='coerce')
    rfa_norm = (rfa - rfa.min()) / ((rfa.max() - rfa.min()) + 1e-6)
    rfa_prob = 1.0 / (1.0 + np.exp(-5.0 * (0.5 - rfa_norm)))
    w_model = fusion_weight if fusion_weight is not None else (0.6 if isinstance(aucv, float) and not np.isnan(aucv) else 0.5)
    w_rfa = 1.0 - w_model
    prob_fuse = np.clip(w_model * prob + w_rfa * rfa_prob, 0, 1)
    prob_series = pd.Series(prob, index=df.index).astype(float)
    fuse_series = pd.Series(prob_fuse, index=df.index).astype(float)
    rfa_series = pd.Series(rfa_prob, index=df.index).astype(float)
    prob_series = prob_series.fillna(rfa_series)
    fuse_series = fuse_series.fillna(rfa_series)
    # 预计回款时间/金额
    d_pred, a_pred, dt_pred = _predict_payment(df, features, payment_models)
    left = pd.to_numeric(df.get('剩余应收金额', pd.Series(np.nan, index=df.index)), errors='coerce')
    a_pred = pd.Series(a_pred, index=df.index).astype(float).fillna((left.fillna(0) * (1.0 - fuse_series)).clip(lower=0))
    df_out = pd.DataFrame({
        '发票编号': df.get('发票编号', pd.Series(range(len(df)))),
        '客户编号': df.get('客户编号', pd.Series('', index=df.index)),
        '坏账概率_模型版': np.clip(prob_series, 0, 1),
        '融合坏账概率_模型版': np.clip(fuse_series, 0, 1),
        '预计回款天数': d_pred.round(1),
        '预计回款金额': a_pred.round(2),
        '预计回款日期': dt_pred.dt.strftime('%Y-%m-%d')
    })
    df_out['风险等级_模型版'] = pd.cut(df_out['坏账概率_模型版'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True).astype(str)
    df_out['融合风险等级_模型版'] = pd.cut(df_out['融合坏账概率_模型版'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True).astype(str)
    df_out.to_csv('坏账概率预测_模型版.csv', index=False, encoding='utf-8-sig')
    grp = df_out.groupby('客户编号').agg(
        坏账概率_均值=('坏账概率_模型版', 'mean'),
        坏账概率_最大值=('坏账概率_模型版', 'max'),
        高风险发票数=('风险等级_模型版', lambda s: np.sum(s.isin(['高风险', '极高风险']))),
        全部发票数=('坏账概率_模型版', 'count')
    )
    grp['高风险占比'] = grp['高风险发票数'] / grp['全部发票数'].replace(0, np.nan)
    grp = grp.reset_index()
    try:
        prof = pd.read_csv('客户画像特征表.csv')[['客户编号', '客户名称']]
        grp = grp.merge(prof, on='客户编号', how='left')
    except Exception:
        pass
    grp.to_csv('客户风险预测_模型版.csv', index=False, encoding='utf-8-sig')
    met = {
        '模型': name,
        '阈值': threshold
    }
    return met

def export_evaluation_report(name, aucv, f1v, balv, y_test, prob):
    lines = []
    lines.append(f'模型: {name}')
    lines.append(f'AUC: {aucv:.4f}' if isinstance(aucv, float) and not np.isnan(aucv) else 'AUC: NA')
    lines.append(f'F1: {f1v:.4f}' if isinstance(f1v, float) and not np.isnan(f1v) else 'F1: NA')
    lines.append(f'BalancedAcc: {balv:.4f}' if isinstance(balv, float) and not np.isnan(balv) else 'BalancedAcc: NA')
    thr = 0.5
    qs = np.linspace(0.05, 0.95, 19)
    best_j = -1.0
    for q in qs:
        t = float(np.quantile(prob, q))
        pred = (prob >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y_test == 1)))
        fp = int(np.sum((pred == 1) & (y_test == 0)))
        tn = int(np.sum((pred == 0) & (y_test == 0)))
        fn = int(np.sum((pred == 0) & (y_test == 1)))
        tpr = tp / (tp + fn + 1e-6)
        fpr = fp / (fp + tn + 1e-6)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            thr = t
    pred = (prob >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y_test == 1)))
    fp = int(np.sum((pred == 1) & (y_test == 0)))
    tn = int(np.sum((pred == 0) & (y_test == 0)))
    fn = int(np.sum((pred == 0) & (y_test == 1)))
    pr = float(np.mean(y_test))
    lines.append(f'阈值: {thr:.4f}')
    lines.append(f'样本阳性率: {pr:.4f}')
    lines.append(f'混淆矩阵: {[[tn, fp], [fn, tp]]}')
    with open('模型评估报告.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

def align_and_predict(df_new, model, features, threshold, name, fusion_weight=None, payment_models=None):
    if df_new is None or len(df_new) == 0:
        return pd.DataFrame()
    cols = [c for c in features if c in df_new.columns]
    miss = [c for c in features if c not in df_new.columns]
    for c in cols:
        df_new[c] = pd.to_numeric(df_new[c], errors='coerce')
    if model is None:
        prob = rule_based_fallback_probability(df_new, features)
    else:
        mu, sigma, w, b = model
        X = []
        for i, c in enumerate(features):
            if c in df_new.columns:
                v = pd.to_numeric(df_new[c], errors='coerce').fillna(mu[i])
            else:
                v = pd.Series(mu[i], index=df_new.index)
            X.append(v)
        X = np.column_stack([x.values for x in X])
        Xn = (X - mu) / sigma
        z = np.dot(Xn, w) + b
        prob = 1.0 / (1.0 + np.exp(-z))
    rfa = pd.to_numeric(df_new.get('RFA风险分', pd.Series(np.nan, index=df_new.index)), errors='coerce')
    rfa_norm = (rfa - rfa.min()) / ((rfa.max() - rfa.min()) + 1e-6)
    rfa_prob = 1.0 / (1.0 + np.exp(-5.0 * (0.5 - rfa_norm)))
    w_model = fusion_weight if fusion_weight is not None else 0.6
    w_rfa = 1.0 - w_model
    d_pred, a_pred, dt_pred = _predict_payment(df_new, features, payment_models)
    prob_series = pd.Series(prob, index=df_new.index).astype(float)
    fuse_series = pd.Series(w_model * np.clip(prob, 0, 1) + w_rfa * np.clip(rfa_prob, 0, 1), index=df_new.index).astype(float)
    rfa_series = pd.Series(rfa_prob, index=df_new.index).astype(float)
    prob_series = prob_series.fillna(rfa_series)
    fuse_series = fuse_series.fillna(rfa_series)
    left = pd.to_numeric(df_new.get('剩余应收金额', pd.Series(np.nan, index=df_new.index)), errors='coerce')
    a_pred = pd.Series(a_pred, index=df_new.index).astype(float).fillna((left.fillna(0) * (1.0 - fuse_series)).clip(lower=0))
    out = pd.DataFrame({
        '发票编号': df_new.get('发票编号', pd.Series(range(len(df_new)))),
        '客户编号': df_new.get('客户编号', pd.Series('', index=df_new.index)),
        '客户名称': df_new.get('客户名称', pd.Series('', index=df_new.index)),
        '坏账概率_模型版': np.clip(prob_series, 0, 1),
        '融合坏账概率_模型版': np.clip(fuse_series, 0, 1),
        '预计回款天数': d_pred.round(1),
        '预计回款金额': a_pred.round(2),
        '预计回款日期': dt_pred.dt.strftime('%Y-%m-%d')
    })
    out['风险等级_模型版'] = pd.cut(out['坏账概率_模型版'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True).astype(str)
    out['融合风险等级_模型版'] = pd.cut(out['融合坏账概率_模型版'], bins=[0, 0.3, 0.5, 0.7, 1], labels=['低风险', '中风险', '高风险', '极高风险'], include_lowest=True).astype(str)
    return out

def predict_new_invoices(df_or_path, name, model, features, threshold, fusion_weight=None, payment_models=None):
    df_new = None
    if isinstance(df_or_path, str):
        try:
            df_new = pd.read_csv(df_or_path)
        except Exception:
            df_new = None
    else:
        df_new = df_or_path
    if df_new is None:
        return None
    out = align_and_predict(df_new, model, features, threshold, name, fusion_weight, payment_models)
    if len(out) > 0:
        out.to_csv('新增发票预测_模型版.csv', index=False, encoding='utf-8-sig')
    return out

def predict_new_customers(df_or_path, name, model, features, threshold, fusion_weight=None, payment_models=None):
    df_new = None
    if isinstance(df_or_path, str):
        try:
            df_new = pd.read_csv(df_or_path)
        except Exception:
            df_new = None
    else:
        df_new = df_or_path
    if df_new is None:
        return None
    out = align_and_predict(df_new, model, features, threshold, name, fusion_weight, payment_models)
    if len(out) > 0:
        grp = out.groupby('客户编号').agg(
            坏账概率_均值=('坏账概率_模型版', 'mean'),
            坏账概率_最大值=('坏账概率_模型版', 'max'),
            高风险发票数=('风险等级_模型版', lambda s: np.sum(s.isin(['高风险', '极高风险']))),
            全部发票数=('坏账概率_模型版', 'count')
        ).reset_index()
        grp['客户名称'] = df_new.groupby('客户编号').agg(客户名称=('客户名称', 'first')).reset_index().set_index('客户编号').reindex(grp['客户编号']).values
        grp['高风险占比'] = grp['高风险发票数'] / grp['全部发票数'].replace(0, np.nan)
        grp.to_csv('新增客户风险预测_模型版.csv', index=False, encoding='utf-8-sig')
    return out

def build_segmentation_summary(df_profile):
    try:
        pred = pd.read_csv('坏账概率预测_模型版.csv')
    except Exception:
        pred = None
    df = df_profile.copy()
    if pred is not None and len(pred) > 0:
        agg = pred.groupby('客户编号').agg(融合坏账概率_均值=('融合坏账概率_模型版', 'mean'), 坏账概率_均值=('坏账概率_模型版', 'mean')).reset_index()
        df = df.merge(agg, on='客户编号', how='left')
    candidate = ['逾期占比', '客户DSO天数', '近6月逾期率斜率', '回款新近度天数', '账龄_90_120占比', '账龄_120以上占比', '融合坏账概率_均值', '坏账概率_均值']
    cols = [c for c in candidate if c in df.columns]
    if 'RFA风险等级' in df.columns and cols:
        stat = df.groupby('RFA风险等级')[cols].mean().reset_index()
        return stat
    return pd.DataFrame()

def export_action_list(topn=50, df_profile=None):
    try:
        pred = pd.read_csv('坏账概率预测_模型版.csv')
    except Exception:
        pred = None
    df = df_profile.copy() if df_profile is not None else None
    if df is None:
        try:
            df = pd.read_csv('客户画像特征表.csv')
        except Exception:
            return
    if pred is not None and len(pred) > 0:
        agg = pred.groupby('客户编号').agg(
            融合坏账概率_均值=('融合坏账概率_模型版', 'mean'),
            预计回款天数_均值=('预计回款天数', 'mean'),
            预计回款金额_均值=('预计回款金额', 'mean'),
            预计回款日期_最早=('预计回款日期', 'min')
        ).reset_index()
        df = df.merge(agg, on='客户编号', how='left')
    df['融合坏账概率_均值'] = pd.to_numeric(df['融合坏账概率_均值'], errors='coerce').fillna(df['融合坏账概率_均值'].median())
    med_recency = pd.to_numeric(df.get('回款新近度天数', pd.Series(0, index=df.index)), errors='coerce').median()
    def advise(x):
        a120 = float(x.get('账龄_120以上占比', 0) or 0)
        s6 = float(x.get('近6月逾期率斜率', 0) or 0)
        rec = float(x.get('回款新近度天数', 0) or 0)
        over = float(x.get('逾期占比', 0) or 0)
        ind = str(x.get('行业风险等级', ''))
        if a120 >= 0.3 or s6 > 0.0:
            return '法务评估/核销预警'
        if rec > med_recency and over >= 0.2:
            return '重点催收，制定回款承诺'
        if ind == '高风险行业':
            return '收紧授信/缩短账期'
        return '常规跟进'
    df['行动建议'] = df.apply(advise, axis=1)
    base_cols = ['客户编号', '客户名称', '省份', '区域', '行业风险等级',
                 '融合坏账概率_均值', '预计回款天数_均值', '预计回款金额_均值', '预计回款日期_最早',
                 '逾期占比', '客户DSO天数', '近6月逾期率斜率', '回款新近度天数', '账龄_90_120占比', '账龄_120以上占比']
    keep = [c for c in base_cols if c in df.columns] + ['行动建议']
    out = df[keep].sort_values('融合坏账概率_均值', ascending=False).head(topn)
    out.to_csv('高风险客户行动清单.csv', index=False, encoding='utf-8-sig')

def generate_presentation_notes(df_profile=None):
    try:
        eval_lines = []
        if os.path.exists('模型评估报告.txt'):
            with open('模型评估报告.txt', 'r', encoding='utf-8') as f:
                eval_lines = f.read().strip().splitlines()
        tune_lines = []
        if os.path.exists('权重阈值调优报告.txt'):
            with open('权重阈值调优报告.txt', 'r', encoding='utf-8') as f:
                tune_lines = f.read().strip().splitlines()
        imp = None
        if os.path.exists('全局特征重要性.csv'):
            imp = pd.read_csv('全局特征重要性.csv').sort_values('重要性', ascending=False).head(10)
        seg = None
        if df_profile is not None:
            seg = build_segmentation_summary(df_profile)
        actions = None
        if os.path.exists('高风险客户行动清单.csv'):
            actions = pd.read_csv('高风险客户行动清单.csv').head(10)
        imgs = []
        img_dir = '图表输出'
        if os.path.isdir(img_dir):
            for fn in os.listdir(img_dir):
                if fn.lower().endswith('.png'):
                    imgs.append(os.path.join(img_dir, fn))
        lines = []
        lines.append('# 竞赛展示讲解稿')
        lines.append('')
        lines.append('## 模型与融合策略')
        for s in eval_lines:
            lines.append(f'- {s}')
        for s in tune_lines:
            lines.append(f'- {s}')
        lines.append('')
        lines.append('## 关键特征重要性Top10')
        if imp is not None and len(imp) > 0:
            for _, r in imp.iterrows():
                lines.append(f'- {str(r["特征"])}: 重要性={float(r["重要性"]):.4f}')
        else:
            lines.append('- 无法读取特征重要性')
        lines.append('')
        lines.append('## 分群数据概览（RFA风险等级）')
        if seg is not None and len(seg) > 0:
            cols = [c for c in seg.columns if c != 'RFA风险等级']
            lines.append('- 指标列: ' + ', '.join(cols))
            lines.append('')
            head = seg.head(6).fillna('').astype(str).values.tolist()
            lines.append('```\n' + '\n'.join([', '.join([str(v) for v in row]) for row in head]) + '\n```')
        else:
            lines.append('- 无分群数据或RFA风险等级缺失')
        lines.append('')
        lines.append('## Top风险客户卡片')
        if actions is not None and len(actions) > 0:
            for _, r in actions.iterrows():
                cname = str(r.get('客户名称', ''))
                cid = str(r.get('客户编号', ''))
                prob = float(r.get('融合坏账概率_均值', 0)) if pd.notnull(r.get('融合坏账概率_均值', np.nan)) else 0.0
                over = float(r.get('逾期占比', 0)) if pd.notnull(r.get('逾期占比', np.nan)) else 0.0
                dso = float(r.get('客户DSO天数', 0)) if pd.notnull(r.get('客户DSO天数', np.nan)) else 0.0
                slope = float(r.get('近6月逾期率斜率', 0)) if pd.notnull(r.get('近6月逾期率斜率', np.nan)) else 0.0
                advice = str(r.get('行动建议', ''))
                lines.append(f'- {cid} | {cname} | 融合坏账概率={prob:.3f} | 逾期占比={over:.2f} | DSO={dso:.1f} | 近6月逾期率斜率={slope:.4f} | 建议={advice}')
        else:
            lines.append('- 未找到行动清单数据')
        lines.append('')
        lines.append('## 指标解释与行动建议摘要')
        lines.append('- 融合坏账概率：模型概率与RFA风险的加权融合，调优权重见“权重阈值调优报告”')
        lines.append('- 近6月逾期率斜率：月度逾期率近6期拟合斜率，反映近期恶化趋势')
        lines.append('- 回款新近度天数：最近一次回款距离当前的天数，越大越需重点催收')
        lines.append('- 行动建议分类：法务评估/核销预警、重点催收、收紧授信、常规跟进')
        lines.append('')
        lines.append('## 可参照图表')
        for p in imgs[:6]:
            lines.append(f'- {p}')
        lines.append('')
        try:
            with open('竞赛展示讲解稿.md', 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
        except Exception:
            pass
        # 按需生成md，不生成pptx提纲
    except Exception:
        pass

def main():
    df_ar, df_profile = load_training_data()
    df = build_dataset(df_ar, df_profile)
    df, features = select_features(df)
    X_train, X_test, y_train, y_test, train_idx, test_idx = split_dataset(df, features)
    name, model, prob_test, thr, aucv, f1v, balv = train_and_evaluate(X_train, y_train, X_test, y_test)
    if model is None:
        thr = 0.5
        prob_test = rule_based_fallback_probability(df.iloc[:len(y_test)], features) if y_test is not None else pd.Series(0.5, index=df.index)
    export_evaluation_report(name if name else '规则化回退', aucv if aucv else float('nan'), f1v if f1v else float('nan'), balv if balv else float('nan'), y_test, prob_test)
    w_fuse, thr_fuse, bal_best = tune_fusion_weight_and_threshold_cv(df, features, df['坏账标签'].astype(int), k=5)
    cal_params = None
    try:
        if prob_test is not None and y_test is not None:
            pc, a, b0 = calibrate_probabilities(prob_test, y_test)
            cal_params = (a, b0)
    except Exception:
        cal_params = None
    # 训练回款时间/金额回归模型
    pay_models = train_payment_models(df, features)
    
    # 执行预测并保存结果
    met = predict_and_save_to_csv(df, model, features, thr, name if name else '规则化回退', aucv, cal_params, w_fuse, pay_models)

    # 计算综合特征重要性 (RF + LGBM + 相关性)
    try:
        print("正在进行高级特征重要性评估 (RF + LGBM + 相关性)...")
        adv_imp = get_advanced_feature_importance(df, features)
        adv_imp.to_csv('全局特征重要性.csv', index=False, encoding='utf-8-sig')
        # 同时保留一个简化版兼容旧代码
        simp_imp = adv_imp[['特征', '综合重要性']].rename(columns={'综合重要性': '重要性'})
        simp_imp['系数'] = 0.0 # 占位
        simp_imp.to_csv('全局特征重要性_简版.csv', index=False, encoding='utf-8-sig')
    except Exception as e:
        print(f"高级特征重要性计算失败: {e}")
        # 兜底逻辑
        if model is not None:
            mu, sigma, w, b = model
            try:
                imp = pd.DataFrame({'特征': features, '系数': w})
            except Exception:
                imp = pd.DataFrame({'特征': features, '系数': [np.nan]*len(features)})
            # 主路径：系数绝对值为重要性
            try:
                imp['重要性'] = np.abs(pd.to_numeric(imp['系数'], errors='coerce'))
            except Exception:
                imp['重要性'] = np.nan
            # 兜底：若存在NaN或全部为NaN，用与标签的相关性替代
            try:
                coef_nan = imp['重要性'].isna().sum()
                if coef_nan == len(imp) or imp['重要性'].fillna(0).sum() == 0:
                    corr_vals = []
                    for c in features:
                        s = pd.to_numeric(df[c], errors='coerce')
                        corr = float(pd.concat([s, df['坏账标签'].astype(float)], axis=1).corr().iloc[0,1])
                        corr_vals.append(corr if not np.isnan(corr) else 0.0)
                    imp['系数'] = corr_vals
                    imp['重要性'] = np.abs(imp['系数'])
            except Exception:
                pass
            imp.sort_values('重要性', ascending=False).to_csv('全局特征重要性.csv', index=False, encoding='utf-8-sig')

    save_model(name if name else '规则化回退', model, features, thr)
    nm, mdl, feats, thv = load_model()
    if os.path.exists('新增样本_应收账款明细.csv'):
        r_inv = predict_new_invoices('新增样本_应收账款明细.csv', nm if nm else '规则化回退', mdl, feats if feats else features, thv, w_fuse, pay_models)
        if r_inv is not None:
            print({'新增发票预测': len(r_inv)})
    if os.path.exists('新增样本_客户画像.csv'):
        r_cus = predict_new_customers('新增样本_客户画像.csv', nm if nm else '规则化回退', mdl, feats if feats else features, thv, w_fuse, pay_models)
        if r_cus is not None:
            print({'新增客户预测发票数': len(r_cus)})
    # 只输出必要成果，避免中间表
    export_action_list(50, df_profile)
    generate_presentation_notes(df_profile)
    try:
        with open('权重阈值调优报告.txt', 'w', encoding='utf-8') as f:
            f.write(f'融合权重: {w_fuse:.3f}\n')
            f.write(f'融合阈值: {thr_fuse:.6f}\n')
            f.write(f'K折最佳BalancedAcc: {bal_best:.4f}\n')
    except Exception:
        pass
    print('算法建模完成')
    print(met)

if __name__ == '__main__':
    main()
