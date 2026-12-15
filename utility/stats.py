"""Thống kê ghép cặp theo hạt giống.

Với một hạt giống, mọi pipeline xuất phát từ cùng tâm k-means++, nên pipeline X và pipeline mốc
(mặc định 'original') tạo thành từng cặp. Với mỗi (dữ liệu, cấu trúc, pipeline, chỉ tiêu):
trung vị và IQR; trung vị của hiệu ghép cặp, quy về hướng "> 0 = tốt hơn mốc"; khoảng bootstrap 95%
của trung vị đó; p của kiểm định Wilcoxon dấu-hạng; hiệu chỉnh Holm trong mỗi bảng (dữ liệu, cấu trúc);
hệ số rank-biserial ghép cặp (cỡ hiệu ứng của Wilcoxon); số lần thắng / hoà / thua.
"""
import numpy as np
import pandas as pd
from scipy import stats as sst

from utility.measures import BETTER


def iqr(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.subtract(*np.percentile(x, [75, 25]))) if x.size else np.nan


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    run = 0.0
    for rank, k in enumerate(idx):
        run = max(run, (m - rank) * p[ok][k])
        adj[k] = min(1.0, run)
    out[ok] = adj
    return out


def paired(x, b, better, rng, n_boot=2000, tie_tol=1e-9):
    sign = 1.0 if better == 'higher' else -1.0
    d = sign * (np.asarray(x, dtype=float) - np.asarray(b, dtype=float))
    d = d[~np.isnan(d)]
    res = {'n_pairs': d.size, 'med_diff': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'p': np.nan,
           'rank_biserial': np.nan, 'wins': 0, 'ties': 0, 'losses': 0}
    if d.size == 0:
        return res
    tol = tie_tol * max(1.0, float(np.nanmedian(np.abs(b))))
    res.update(wins=int((d > tol).sum()), ties=int((np.abs(d) <= tol).sum()), losses=int((d < -tol).sum()))
    res['med_diff'] = float(np.median(d))
    boot = np.median(rng.choice(d, size=(n_boot, d.size), replace=True), axis=1)
    res['ci_lo'], res['ci_hi'] = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    nz = d[np.abs(d) > tol]
    if nz.size == 0:
        res['p'], res['rank_biserial'] = 1.0, 0.0
        return res
    ranks = sst.rankdata(np.abs(nz))
    wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    res['rank_biserial'] = float((wp - wm) / (wp + wm))
    try:
        res['p'] = float(sst.wilcoxon(nz, zero_method='wilcox', alternative='two-sided').pvalue)
    except ValueError:
        res['p'] = 1.0
    return res


def compare(runs, metrics, baseline='original', by=('dataset', 'structure'), seed=0, pair_on='seed'):
    """Bảng so sánh mọi pipeline với pipeline mốc, ghép cặp theo cột pair_on."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in runs.groupby(list(by), sort=False):
        base = g[g.pipeline == baseline].set_index(pair_on)
        if base.empty:
            continue
        block = []
        for pipe, gp in g.groupby('pipeline', sort=False):
            gp = gp.set_index(pair_on)
            for m in metrics:
                if m not in gp or m not in base or gp[m].isna().all():
                    continue
                common = gp.index.intersection(base.index)
                x, b = gp.loc[common, m].astype(float), base.loc[common, m].astype(float)
                better = BETTER.get(m, 'higher')
                vals = gp[m].astype(float)
                r = {'pipeline': pipe, 'metric': m, 'better': better,
                     'median': float(np.nanmedian(vals)), 'iqr': iqr(vals), 'mean': float(np.nanmean(vals)),
                     'worst': float(np.nanmax(vals) if better == 'lower' else np.nanmin(vals)),
                     'baseline_median': float(np.nanmedian(b)) if len(b) else np.nan}
                bm = r['baseline_median']
                r['rel_change'] = (r['median'] - bm) / abs(bm) if (bm == bm and bm != 0) else np.nan
                if pipe != baseline:
                    r.update(paired(x.values, b.values, better, rng))
                block.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), **r})
        ps = holm([b.get('p', np.nan) for b in block])
        for b, ph in zip(block, ps):
            b['p_holm'] = ph
        rows += block
    return pd.DataFrame(rows)


def verdict(row, baseline='original', alpha=0.05):
    """'tốt hơn' / 'kém hơn' / 'không khác biệt' / 'mốc' cho bảng điểm."""
    if row.get('pipeline') == baseline:
        return 'mốc'
    p = row.get('p_holm', np.nan)
    if p == p and p < alpha:
        return 'tốt hơn' if row.get('med_diff', 0) > 0 else 'kém hơn'
    return 'không khác biệt'
