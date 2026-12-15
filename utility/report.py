"""Bảng, biểu đồ và trang report.html cho một thư mục kết quả (results/<thí nghiệm>/).

    python main.py report results/main        vẽ lại từ CSV đã có
    python main.py report results             thêm trang results/index.html dẫn tới mọi báo cáo

Quy ước hình (một hệ thống cho mọi biểu đồ):
  * màu đi theo pipeline, không theo thứ hạng: 'original' gần đen, 'kmeans' xám, các hướng lấy các ô màu
    phân loại theo thứ tự cấu hình (tối đa 8); biểu đồ chấm dùng một màu cho mọi hướng vì tên đã ở trục;
  * mỗi biểu đồ một trục giá trị; trục log ghi 1k, 10k, 1M; ba cỡ chữ 9 / 8 / 7 pt ở bề rộng 7,2 in;
  * thang phân kỳ xanh (tốt hơn) / đỏ (kém hơn) với điểm giữa xám tại 0 cho bảng điểm;
  * tiêu đề mỗi hình là câu kết luận tính từ chính số liệu; chú thích dưới hình ghi n, đơn vị lặp, điều
    giữ cố định; mỗi hình có bảng số đi kèm (tables/*.csv, *.md) nên không số nào chỉ mang bằng màu.
"""
import base64
import glob
import html
import io
import json
import os
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from utility.measures import BETTER, LABELS_VI  # noqa: E402
from utility.stats import compare  # noqa: E402

PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, AXIS, GRID, SURF = '#191919', '#666666', '#b8b8b8', '#ececec', '#ffffff'
BASE_COLOR, CLASSIC_COLOR, VARIANT_COLOR = '#191919', '#8a8a8a', '#257de0'
DIVERGING = LinearSegmentedColormap.from_list('kem_tot', ['#c62f30', '#efefef', '#1b64be'])
SEQUENTIAL = LinearSegmentedColormap.from_list('xanh', ['#f2f6fc', '#9cc3ee', '#257de0', '#0d3f7a'])
WIDTH = 7.2                                    # bề rộng hình (in) = một trang; chữ nhỏ nhất 7 pt
CLASSICAL = ('kmeans', 'delta_kmeans')
STRUCTS = ['q1:1', 'q1:k', 'qM:k']

MAIN_METRICS = ['sse_ratio', 'ari_km', 'assign_acc_mean', 'assign_acc_first', 'ceiling_first', 'sampling_err_mean',
                'regret_mean', 'shots_total', 'useful_fraction', 'circuits_total', 'iterations', 'vmeasure_truth',
                'nmi_truth', 'silhouette', 'sim_paper']
SCORE_METRICS = ['sse_ratio', 'ari_km', 'assign_acc_mean', 'ceiling_first', 'sampling_err_mean', 'shots_total',
                 'useful_fraction', 'circuits_total']
RES_METRICS = ['qubits', 'cx', 'depth']
SHORT = {'sse_ratio': 'SSE/SSE k-Means', 'ari_km': 'ARI với k-Means', 'assign_acc_mean': 'Gán đúng (TB)',
         'ceiling_first': 'Trần (shot ∞)', 'sampling_err_mean': 'Lỗi lấy mẫu', 'shots_total': 'Tổng shot',
         'useful_fraction': 'Shot hữu ích', 'circuits_total': 'Số mạch', 'qubits': 'Qubit', 'cx': 'CX',
         'depth': 'Độ sâu'}
COUNT_METRICS = {'shots_total', 'circuits_total', 'shots', 'qubits', 'cx', 'depth', 'gates', 'gates_hl', 'depth_hl',
                 'twoq_isa', 'depth_isa', 'shots_per_iter', 'circuits', 'shots_per_circuit', 'shots_per_iter_fixed',
                 'circuits_per_iter'}
# Bảng 6 của bài (IRIS, K = 3, M1 = M = 150; Qiskit 0.39, biên dịch về rx, ry, rz, p, cx ở mức tối ưu 1)
PAPER_TABLE6 = {'q1:1': {'qubits': 5, 'gates': 405, 'depth': 307, 'shots_per_circuit': 1024},
                'q1:k': {'qubits': 9, 'gates': 1249, 'depth': 951, 'shots_per_circuit': 3072},
                'qM:k': {'qubits': 23, 'gates': 118819, 'depth': 90949, 'shots_per_circuit': 460800}}

FIG_HOOK = None        # nếu đặt: hàm (fig, path) được gọi sau khi lưu, trước khi đóng hình (dùng để kiểm bố cục)

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'figure.titlesize': 9, 'figure.labelsize': 9, 'axes.titleweight': 'regular',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': AXIS,
    'axes.linewidth': 0.8, 'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'text.color': INK, 'axes.grid': False,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
    'lines.linewidth': 1.8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
})


# =============================================================================================
# Tiện ích
# =============================================================================================
def _si(v, pos=None):
    """Số lớn có hậu tố k / M (1k, 10k, 2.3M)."""
    a = abs(v)
    if a >= 1e6:
        return ('%.3g' % (v / 1e6)) + 'M'
    if a >= 1e3:
        return ('%.3g' % (v / 1e3)) + 'k'
    return '%.3g' % v


def _log_axis(ax, axis='x'):
    getattr(ax, 'set_' + axis + 'scale')('log')
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_formatter(FuncFormatter(_si))
    a.set_minor_formatter(NullFormatter())


def _fmt(v, metric=''):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '–'
    if metric in COUNT_METRICS or metric.startswith('shots'):
        return _si(float(v))
    if metric == 'sim_paper':
        return '%.1f' % v
    if metric == 'iterations':
        return '%.1f' % v
    return '%.3f' % v


def _pct(v):
    if v != v:
        return '–'
    if abs(v) >= 9.995:
        return '>+999%' if v > 0 else '<−999%'
    if abs(v) < 0.005:
        return '0%'
    return ('%+.0f%%' % (v * 100)).replace('-', '−')


def _better_cue(metric):
    return 'cao hơn = tốt hơn →' if BETTER.get(metric, 'higher') == 'higher' else '← thấp hơn = tốt hơn'


def _colors(pipes, baseline='original'):
    """Màu cố định theo pipeline: mốc gần đen, k-Means xám, các hướng lấy ô màu theo thứ tự."""
    out, k = {}, 0
    for p in pipes:
        if p == baseline:
            out[p] = BASE_COLOR
        elif p in CLASSICAL:
            out[p] = CLASSIC_COLOR
        else:
            out[p] = PALETTE[k % len(PALETTE)]
            k += 1
    return out


def _suptitle(fig, text, **kw):
    """Tiêu đề hình (câu kết luận), xuống dòng để không vượt bề rộng 7,2 in ở cỡ 9 pt."""
    kw.setdefault('x', 0.01)
    kw.setdefault('ha', 'left')
    kw.setdefault('y', 1.0)
    kw.setdefault('va', 'bottom' if kw['y'] >= 1.0 else 'top')     # dòng thêm đi lên, không đè tiêu đề bảng con
    fig.suptitle(textwrap.fill(text, 108), **kw)


def _save(fig, path):
    fig.savefig(path)
    if FIG_HOOK is not None:
        FIG_HOOK(fig, path)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _df_html(df):
    return df.to_html(index=False, escape=True, classes='tbl', border=0, na_rep='–')


def _df_md(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join('–' if (isinstance(x, float) and np.isnan(x)) else str(x) for x in r) + ' |')
    return '\n'.join(lines)


def _save_table(df, out_dir, name):
    os.makedirs(os.path.join(out_dir, 'tables'), exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'tables', name + '.csv'), index=False)
    with open(os.path.join(out_dir, 'tables', name + '.md'), 'w', encoding='utf-8') as f:
        f.write(_df_md(df) + '\n')


def _figure(b64, alt, caption):
    return ("<figure><img alt='" + html.escape(alt) + "' src='data:image/png;base64," + b64 + "'><figcaption>"
            + caption + '</figcaption></figure>')


def _order(values, preferred):
    vals = list(dict.fromkeys(values))
    return [v for v in preferred if v in vals] + [v for v in vals if v not in preferred]


def _facet_headers(axes, datasets, structures):
    for c, st in enumerate(structures):
        axes[0][c].set_title(st)
    for r, ds in enumerate(datasets):
        axes[r][-1].annotate(str(ds).upper(), xy=(1.03, 0.5), xycoords='axes fraction', rotation=270,
                             va='center', ha='left', fontsize=9)


def _best_by_panel(med, better):
    """med: dict (panel) -> Series(pipeline -> trung vị). Trả về chuỗi 'X ở mọi ô' hoặc 'X (4/6 ô), Y (2/6 ô)'."""
    wins, tied = {}, False
    for s in med.values():
        s = s.dropna()
        if s.empty:
            continue
        best = s.min() if better == 'lower' else s.max()
        winners = s.index[np.isclose(s.values, best, rtol=1e-9, atol=1e-12)]
        tied = tied or len(winners) > 1
        for p in winners:
            wins[p] = wins.get(p, 0) + 1
    n = len(med)
    if not wins:
        return ''
    top = sorted(wins.items(), key=lambda kv: -kv[1])
    note = ' (có ô đồng hạng)' if tied else ''
    if top[0][1] == n and len([1 for _, k in top if k == n]) == 1:
        return top[0][0] + ' ở mọi ô' + note
    return ', '.join(p + ' (' + str(k) + '/' + str(n) + ' ô)' for p, k in top[:3]) + note


# =============================================================================================
# Bảng
# =============================================================================================
def _key_order(key):
    """Thứ tự bảng: IRIS trước WINE, q1:1, q1:k, qM:k, rồi theo giá trị còn lại."""
    ds_rank = {'iris': 0, 'wine': 1}.get(key[0], 2)
    st_rank = STRUCTS.index(key[1]) if len(key) > 1 and key[1] in STRUCTS else 9
    return (ds_rank, str(key[0]), st_rank) + tuple(str(k) for k in key[2:])


def main_tables(runs, cmp, baseline, by=('dataset', 'structure'), pipes=None):
    """Trung vị [IQR] mỗi pipeline; ▲ / ▼ = tốt hơn / kém hơn mốc có ý nghĩa (Wilcoxon ghép cặp, Holm, α = 0,05)."""
    out = {}
    groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in runs.groupby(list(by), sort=False)}
    for key in sorted(groups, key=_key_order):
        g = groups[key]
        c = cmp
        for col, v in zip(by, key):
            c = c[c[col] == v]
        rows = []
        order = [p for p in (pipes or []) if p in set(g.pipeline)] + [p for p in g.pipeline.unique() if p not in (pipes or [])]
        for pipe in order:
            row = {'pipeline': pipe}
            for m in MAIN_METRICS:
                cm = c[(c.pipeline == pipe) & (c.metric == m)]
                if cm.empty:
                    continue
                r = cm.iloc[0]
                cell = _fmt(r['median'], m) + ' [' + _fmt(r['iqr'], m) + ']'
                p = r.get('p_holm', np.nan)
                if pipe != baseline and p == p and p < 0.05:
                    cell += ' ▲' if r['med_diff'] > 0 else ' ▼'
                row[LABELS_VI.get(m, m)] = cell
            rows.append(row)
        out[key] = pd.DataFrame(rows)
    return out


def scorecard_frame(cmp, res, baseline):
    """Thay đổi tương đối của trung vị so với mốc, quy về 'dương = tốt hơn', và cờ có ý nghĩa."""
    rows = []
    for _, r in cmp.iterrows():
        if r['metric'] not in SCORE_METRICS or r['pipeline'] == baseline:
            continue
        b, x = r['baseline_median'], r['median']
        rel = np.nan if (b != b or b == 0 or x != x) else (x - b) / abs(b) * (1 if r['better'] == 'higher' else -1)
        p = r.get('p_holm', np.nan)
        rows.append({'dataset': r['dataset'], 'structure': r['structure'], 'pipeline': r['pipeline'],
                     'metric': r['metric'], 'rel': rel, 'sig': bool(p == p and p < 0.05), 'median': x,
                     'baseline_median': b, 'p_holm': p})
    if res is not None and len(res):
        for (ds, st), g in res.groupby(['dataset', 'structure']):
            bl = g[g.pipeline == baseline]
            if bl.empty:
                continue
            for _, r in g.iterrows():
                if r['pipeline'] == baseline:
                    continue
                for m in RES_METRICS:
                    b, x = float(bl.iloc[0][m]), float(r[m])
                    rows.append({'dataset': ds, 'structure': st, 'pipeline': r['pipeline'], 'metric': m,
                                 'rel': (b - x) / abs(b) if b else np.nan, 'sig': True, 'median': x,
                                 'baseline_median': b, 'p_holm': np.nan})
    return pd.DataFrame(rows)


# =============================================================================================
# Biểu đồ
# =============================================================================================
def chart_scorecard(sc, ds, pipes, structures, path, baseline='original'):
    metrics = [m for m in SCORE_METRICS + RES_METRICS if m in set(sc.metric)]
    rows_p = [p for p in pipes if p in set(sc.pipeline) and p != baseline]
    n_r, n_c = len(rows_p), len(metrics)
    h_ax = 0.27 * n_r                           # chiều cao một bảng (in)
    top, bottom, gap = 1.25, 0.95, 0.45         # chỗ cho tiêu đề + thang màu, nhãn cột xoay, tiêu đề bảng sau
    H = top + bottom + h_ax * len(structures) + gap * (len(structures) - 1)
    fig, axes = plt.subplots(len(structures), 1, squeeze=False, figsize=(WIDTH, H),
                             gridspec_kw={'hspace': gap / h_ax})
    fig.subplots_adjust(top=1 - top / H, bottom=bottom / H, left=0.14, right=0.99)
    n_better = n_worse = 0
    for k, st in enumerate(structures):
        ax = axes[k][0]
        g = sc[(sc.dataset == ds) & (sc.structure == st)]
        M = np.full((n_r, n_c), np.nan)
        S = np.zeros((n_r, n_c), dtype=bool)
        for i, p in enumerate(rows_p):
            for j, m in enumerate(metrics):
                c = g[(g.pipeline == p) & (g.metric == m)]
                if len(c):
                    M[i, j], S[i, j] = c.iloc[0]['rel'], c.iloc[0]['sig']
        stat = np.isin(np.array(metrics), SCORE_METRICS)[None, :] & np.isin(np.array(rows_p), CLASSICAL, invert=True)[:, None]
        n_better += int((S & (M > 0.005) & stat).sum())
        n_worse += int((S & (M < -0.005) & stat).sum())
        shown = np.where(S & ~np.isnan(M), np.clip(np.nan_to_num(M), -0.5, 0.5), 0.0)
        ax.imshow(shown, cmap=DIVERGING, vmin=-0.5, vmax=0.5, aspect='auto')
        for i in range(n_r):
            for j in range(n_c):
                v = M[i, j]
                txt = '–' if v != v else _pct(v) + ('' if S[i, j] else '\nn.s.')
                r_, g_, b_, _ = DIVERGING(shown[i, j] + 0.5)
                lum = 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_
                ax.text(j, i, txt, ha='center', va='center', fontsize=7, linespacing=0.9,
                        color=SURF if lum < 0.45 else INK)
        ax.set_xticks(range(n_c))
        ax.set_xticklabels([SHORT.get(m, m) for m in metrics] if k == len(structures) - 1 else [''] * n_c,
                           rotation=30, ha='right')
        ax.tick_params(axis='both', length=0)
        ax.set_yticks(range(n_r))
        ax.set_yticklabels(rows_p)
        ax.set_title(st)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, n_c, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n_r, 1), minor=True)
        ax.grid(which='minor', color=SURF, linewidth=2)
        ax.tick_params(which='minor', length=0)
    pos = axes[0][0].get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.55 / H, pos.width, 0.1 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-0.5, 0.5)), cax=cax,
                      orientation='horizontal')
    cb.set_ticks([-0.5, -0.25, 0, 0.25, 0.5])
    cb.set_ticklabels(['≤ −50%', '−25%', '0', '+25%', '≥ +50%'])
    cb.outline.set_visible(False)
    cax.xaxis.set_ticks_position('bottom')
    cax.xaxis.set_label_position('top')
    cb.set_label('Thay đổi so với pipeline gốc, quy về dương = tốt hơn (màu bão hoà ở ±50%; ô xám n.s. = '
                 'không khác biệt có ý nghĩa)', fontsize=8, labelpad=3)
    _suptitle(fig, str(ds).upper() + ': ' + str(n_better) + ' ô tốt hơn, ' + str(n_worse)
                 + ' ô kém hơn pipeline gốc có ý nghĩa thống kê (cột Qubit, CX, Độ sâu là số xác định)',
                 x=0.01, ha='left', y=1 - 0.05 / H, va='top')
    return _save(fig, path)


def chart_strip(runs, metric, pipes, structures, datasets, path, log=False, baseline='original'):
    """Phân bố qua các hạt giống: chấm nhỏ = một hạt giống, vạch dọc = trung vị, đoạn ngang = IQR."""
    n_p = len(pipes)
    fig, axes = plt.subplots(len(datasets), len(structures), squeeze=False, sharey=True, sharex='row',
                             figsize=(WIDTH, len(datasets) * (0.2 * n_p + 0.6) + 0.75),
                             gridspec_kw={'wspace': 0.08, 'hspace': 0.45})
    col = {p: (BASE_COLOR if p == baseline else CLASSIC_COLOR if p in CLASSICAL else VARIANT_COLOR) for p in pipes}
    rng = np.random.default_rng(0)
    better = BETTER.get(metric, 'higher')
    med = {}
    for r, ds in enumerate(datasets):
        for c, st in enumerate(structures):
            ax = axes[r][c]
            g = runs[(runs.dataset == ds) & (runs.structure == st)]
            med[(ds, st)] = g[~g.pipeline.isin(CLASSICAL)].groupby('pipeline')[metric].median()
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            for i, p in enumerate(pipes):
                v = g.loc[g.pipeline == p, metric].astype(float).dropna().values
                if v.size == 0:
                    ax.text(0.03, i, 'n.d.', transform=tr, va='center', fontsize=7, color=INK2)
                    continue
                ax.scatter(v, i + rng.uniform(-0.2, 0.2, v.size), s=5, color=col[p], alpha=0.35, lw=0, zorder=2)
                q1, md, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([q1, q3], [i, i], color=col[p], lw=1.6, zorder=3, solid_capstyle='butt')
                ax.plot([md], [i], marker='|', ms=9, mew=2.2, color=col[p], zorder=4)
            if log:
                _log_axis(ax, 'x')
            ax.margins(x=0.06)
            ax.set_ylim(n_p - 0.5, -0.5)
            ax.set_yticks(range(n_p))
            ax.set_yticklabels(pipes)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    _facet_headers(axes, datasets, structures)
    best = _best_by_panel(med, better)
    _suptitle(fig, LABELS_VI.get(metric, metric) + ': trung vị tốt nhất trong các pipeline lượng tử là ' + best,
                 x=0.01, ha='left', y=1.0)
    fig.supxlabel(LABELS_VI.get(metric, metric) + '   (' + _better_cue(metric) + ')', y=0.0)
    return _save(fig, path)


def chart_lines(df, x, y, pipes, path, xlabel, ylabel, title, logx=False, hline=None, baseline='original',
                datasets=None, structures=None):
    datasets = datasets or _order(df.dataset, ['iris', 'wine'])
    structures = structures or _order(df.structure, STRUCTS)
    fig, axes = plt.subplots(len(datasets), len(structures), squeeze=False, sharex=True, sharey='row',
                             figsize=(WIDTH, 2.0 * len(datasets) + 1.0), gridspec_kw={'wspace': 0.08, 'hspace': 0.35})
    col = _colors(pipes, baseline)
    for r, ds in enumerate(datasets):
        for c, st in enumerate(structures):
            ax = axes[r][c]
            g = df[(df.dataset == ds) & (df.structure == st)]
            for p in pipes:
                gp = g[g.pipeline == p]
                if gp.empty:
                    continue
                s = gp.groupby(x)[y].median().sort_index()
                ax.plot(s.index, s.values, marker='o', ms=3.5, color=col[p], mec=SURF, mew=0.8, zorder=3,
                        ls='--' if p in CLASSICAL else '-', lw=1.6 if p != baseline else 2.2)
            if hline is not None:
                ax.axhline(hline, color=AXIS, lw=0.9, ls=':', zorder=1)
            if logx:
                _log_axis(ax, 'x')
            ax.margins(x=0.04, y=0.08)
            ax.grid(axis='y', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axes[r][0].set_ylabel(ylabel)
    _facet_headers(axes, datasets, structures)
    handles = [Line2D([], [], color=col[p], marker='o', ms=3.5, ls='--' if p in CLASSICAL else '-',
                      lw=1.6 if p != baseline else 2.2) for p in pipes if p in set(df.pipeline)]
    labels = [p for p in pipes if p in set(df.pipeline)]
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=min(len(labels), 6),
               handlelength=2.2, columnspacing=1.2)
    fig.supxlabel(xlabel, y=0.035)
    _suptitle(fig, title, x=0.01, ha='left', y=1.0)
    return _save(fig, path)


def chart_pareto(runs, pipes, path, baseline='original'):
    datasets = _order(runs.dataset, ['iris', 'wine'])
    structures = _order(runs.structure, STRUCTS)
    fig, axes = plt.subplots(len(datasets), len(structures), squeeze=False, sharey='row',
                             figsize=(WIDTH, 2.1 * len(datasets) + 1.0), gridspec_kw={'wspace': 0.1, 'hspace': 0.4})
    col = _colors(pipes, baseline)
    cheapest = {}
    for r, ds in enumerate(datasets):
        for c, st in enumerate(structures):
            ax = axes[r][c]
            g = runs[(runs.dataset == ds) & (runs.structure == st)]
            best = (np.inf, None)
            for p in pipes:
                gp = g[g.pipeline == p]
                if gp.empty or p in CLASSICAL:
                    continue
                s = gp.groupby('shots_base').agg(shots=('shots_total', 'median'), q=('sse_ratio', 'median')).sort_values('shots')
                ax.plot(s.shots, s.q, '-o', color=col[p], ms=3.5, mec=SURF, mew=0.8, lw=1.6 if p != baseline else 2.2)
                ok = s[s.q <= 1.01]
                if len(ok) and ok.shots.min() < best[0]:
                    best = (ok.shots.min(), p)
            cheapest[(ds, st)] = best[1]
            _log_axis(ax, 'x')
            ax.margins(x=0.05, y=0.08)
            ax.grid(axis='y', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axes[r][0].set_ylabel('SSE / SSE k-Means')
    _facet_headers(axes, datasets, structures)
    labels = [p for p in pipes if p in set(runs.pipeline) and p not in CLASSICAL]
    handles = [Line2D([], [], color=col[p], marker='o', ms=3.5, lw=1.6 if p != baseline else 2.2) for p in labels]
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=min(len(labels), 6))
    fig.supxlabel('Tổng shot cả lần chạy, trung vị (log)   (← ít hơn = rẻ hơn; trục dọc: thấp hơn = tốt hơn)',
                  y=0.035)
    wins = pd.Series([v for v in cheapest.values() if v]).value_counts()
    head = ('Ít shot nhất để SSE ≤ 1,01 × k-Means: ' + ', '.join(p + ' (' + str(k) + '/' + str(len(cheapest)) + ' ô)'
                                                                 for p, k in wins.items())) if len(wins) else \
        'Không pipeline nào đạt SSE ≤ 1,01 × k-Means ở các mức shot đã chạy'
    _suptitle(fig, head, x=0.01, ha='left', y=1.0)
    return _save(fig, path)


def chart_resource_dots(res, metric, pipes, path, log=False, baseline='original'):
    datasets = _order(res.dataset, ['iris', 'wine'])
    structures = _order(res.structure, STRUCTS)
    n_p = len(pipes)
    fig, axes = plt.subplots(len(datasets), len(structures), squeeze=False, sharey=True, sharex='row',
                             figsize=(WIDTH, len(datasets) * (0.19 * n_p + 0.55) + 0.7),
                             gridspec_kw={'wspace': 0.08, 'hspace': 0.45})
    col = {p: (BASE_COLOR if p == baseline else VARIANT_COLOR) for p in pipes}
    med = {}
    for r, ds in enumerate(datasets):
        for c, st in enumerate(structures):
            ax = axes[r][c]
            g = res[(res.dataset == ds) & (res.structure == st)].set_index('pipeline')
            med[(ds, st)] = g[metric].astype(float) if metric in g else pd.Series(dtype=float)
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            for i, p in enumerate(pipes):
                v = float(g.loc[p, metric]) if (p in g.index and metric in g and g.loc[p, metric] == g.loc[p, metric]) else np.nan
                if v != v:
                    ax.text(0.03, i, 'n.d.', transform=tr, va='center', fontsize=7, color=INK2)
                    continue
                ax.plot([v], [i], 'o', ms=5, color=col[p], mec=SURF, mew=0.8, zorder=3)
            if log:
                _log_axis(ax, 'x')
            ax.margins(x=0.08)
            ax.set_ylim(n_p - 0.5, -0.5)
            ax.set_yticks(range(n_p))
            ax.set_yticklabels(pipes)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    _facet_headers(axes, datasets, structures)
    _suptitle(fig, LABELS_VI.get(metric, metric) + ' của một mạch: ít nhất ' + _best_by_panel(med, 'lower'),
                 x=0.01, ha='left', y=1.0)
    fig.supxlabel(LABELS_VI.get(metric, metric) + (' (log)' if log else '') + '   (' + _better_cue(metric) + ')', y=0.0)
    return _save(fig, path)


def chart_noise_heatmap(noise, ds, pipes, levels, path):
    g0 = noise[noise.dataset == ds]
    structures = _order(g0.structure, STRUCTS)
    n_r, n_c = len(pipes), len(levels)
    h_ax = 0.24 * n_r                           # chiều cao một bảng (in)
    top, bottom, gap = 0.45, 1.25, 0.45         # tiêu đề; nhãn cột xoay + nhãn trục; tiêu đề bảng sau
    H = top + bottom + h_ax * len(structures) + gap * (len(structures) - 1)
    fig, axes = plt.subplots(len(structures), 1, squeeze=False, figsize=(WIDTH, H),
                             gridspec_kw={'hspace': gap / h_ax})
    fig.subplots_adjust(top=1 - top / H, bottom=bottom / H, left=0.14, right=0.99)
    best_hi = {}
    for k, st in enumerate(structures):
        ax = axes[k][0]
        g = g0[g0.structure == st]
        M = np.full((n_r, n_c), np.nan)
        for i, p in enumerate(pipes):
            for j, lv in enumerate(levels):
                v = g[(g.pipeline == p) & (g.noise == lv)]['accuracy']
                if len(v):
                    M[i, j] = float(v.median())
        ax.imshow(np.nan_to_num(M, nan=0.0), cmap=SEQUENTIAL, vmin=0.0, vmax=1.0, aspect='auto')
        for i in range(n_r):
            for j in range(n_c):
                v = M[i, j]
                ax.text(j, i, '–' if v != v else '%.2f' % v, ha='center', va='center', fontsize=7,
                        color=SURF if (v == v and v > 0.55) else INK)
        ax.set_xticks(range(n_c))
        ax.set_xticklabels(levels if k == len(structures) - 1 else [''] * n_c, rotation=25, ha='right')
        ax.set_yticks(range(n_r))
        ax.set_yticklabels(pipes)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(st)
        last = M[:, -1]
        if np.isfinite(last).any():
            top_v = np.nanmax(last)
            best_hi[st] = ' / '.join(p for p, v in zip(pipes, last) if v == v and np.isclose(v, top_v))
    head = str(ds).upper() + ': gán đúng (trung vị) theo mức nhiễu; cao nhất ở cột ' + str(levels[-1]) + ': ' + \
        '; '.join(p + ' (' + st + ')' for st, p in best_hi.items())
    _suptitle(fig, head, x=0.01, ha='left', y=1.0)
    fig.supxlabel('Mức nhiễu (p2 = lỗi cổng 2 qubit, ro = lỗi đọc; FakeKingston = nhiễu hiệu chuẩn của thiết bị giả)\n'
                  'màu: 0 → 1, cao hơn = tốt hơn', y=0.1 / H, va='bottom', fontsize=8)
    return _save(fig, path)


def chart_agreement(runs, metric, path):
    """Mỗi chấm một lần chạy: trục ngang = backend exact, trục dọc = Aer (cùng hạt giống, cùng pipeline)."""
    a = runs[runs.backend == 'exact'].set_index(['dataset', 'structure', 'pipeline', 'seed'])[metric]
    b = runs[runs.backend == 'aer'].set_index(['dataset', 'structure', 'pipeline', 'seed'])[metric]
    j = pd.concat([a.rename('exact'), b.rename('aer')], axis=1).dropna().reset_index()
    j = j[~j.pipeline.isin(CLASSICAL)]
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    structures = _order(j.structure, STRUCTS)
    marks = {'q1:1': 'o', 'q1:k': 's', 'qM:k': '^'}
    cols = {'iris': PALETTE[0], 'wine': PALETTE[1]}
    for ds in _order(j.dataset, ['iris', 'wine']):
        for st in structures:
            g = j[(j.dataset == ds) & (j.structure == st)]
            ax.scatter(g.exact, g.aer, s=14, marker=marks.get(st, 'o'), color=cols.get(ds, INK2), alpha=0.75,
                       lw=0, label=str(ds).upper() + ' · ' + st)
    lo, hi = float(np.nanmin(j[['exact', 'aer']].values)), float(np.nanmax(j[['exact', 'aer']].values))
    pad = (hi - lo) * 0.06 + 1e-9
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, lw=0.9, ls=':', zorder=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(LABELS_VI.get(metric, metric) + ' — backend exact')
    ax.set_ylabel('Cùng chỉ tiêu — mạch Qiskit trên Aer')
    md = float(np.median(np.abs(j.aer - j.exact))) if len(j) else np.nan
    ax.set_title('Trung vị |Aer − exact| = ' + ('%.3f' % md) + ' (n = ' + str(len(j)) + ' cặp)')
    ax.legend(loc='upper left', fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    return _save(fig, path)


# =============================================================================================
# Trang báo cáo
# =============================================================================================
CSS = """
:root{--bg:#f7f7f7;--surf:#fff;--ink:#191919;--ink2:#5e5e5e;--line:#e4e4e4}
@media (prefers-color-scheme: dark){:root:not([data-theme=light]){--bg:#0e0e0e;--surf:#191919;--ink:#efefef;--ink2:#a0a0a0;--line:#333}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 6px} h2{font-size:18px;margin:34px 0 8px;border-top:1px solid var(--line);padding-top:16px}
h3{font-size:15px;margin:18px 0 6px} .note{color:var(--ink2);font-size:13px}
figure{margin:12px 0 18px;background:#fff;border-radius:8px;padding:10px;overflow-x:auto;color:#191919}
figure img{max-width:100%;height:auto;display:block}
figcaption{font-size:12.5px;color:#4a4a4a;margin-top:6px}
.tbl{border-collapse:collapse;font-size:12px;margin:6px 0 14px;background:var(--surf);display:block;overflow-x:auto}
.tbl th,.tbl td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap}
.tbl th:first-child,.tbl td:first-child{text-align:left}
code{font-size:12px} nav a{margin-right:12px}
"""


def _read(out_dir, name):
    p = os.path.join(out_dir, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _config_line(exp, runs):
    p = exp.get('params', {})
    p = p[0] if isinstance(p, list) and p else p
    seeds = p.get('seed', [])
    get = lambda k: ', '.join(map(str, p.get(k, ['–'])))  # noqa: E731
    return ('Dữ liệu: ' + get('dataset_name') + ' · tiền xử lý ' + get('preprocessing') + ' · K = ' + get('K')
            + ' · cấu trúc: ' + ', '.join({1: 'q1:1', 2: 'q1:k', 3: 'qM:k'}.get(q, str(q)) for q in p.get('quantization', []))
            + ' · M1 = ' + get('M1') + ' (None = M) · shots = ' + get('shots') + ' (None = 1024 / K·1024 / K·M1·1024, chặn 500k)'
            + ' · shot mỗi cặp ' + get('shots_base') + ' · tối đa ' + get('max_iterations') + ' vòng · sc_tresh '
            + get('sc_tresh') + ' · ' + str(len(seeds)) + ' hạt giống ghép cặp (' + (str(seeds[0]) + '…' if seeds else '')
            + ') · backend ' + get('backend') + '. Mọi pipeline dùng cùng dữ liệu, cùng tâm k-means++ cho mỗi hạt giống, '
            'cùng luật dừng và cùng backend.')


def _sibling(out_dir, name):
    """Tìm file ở thư mục kết quả hoặc ở thư mục anh em 'resources' (kết quả của thí nghiệm 'resources')."""
    for p in (os.path.join(out_dir, name), os.path.join(os.path.dirname(os.path.abspath(out_dir)), 'resources', name)):
        if os.path.exists(p):
            return pd.read_csv(p)
    return None


def render(out_dir, baseline='original'):
    fig_dir = os.path.join(out_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    exp = {}
    if os.path.exists(os.path.join(out_dir, 'config_used.json')):
        with open(os.path.join(out_dir, 'config_used.json'), encoding='utf-8') as f:
            exp = json.load(f)
    try:
        import config as _config
        line_pref = _config.LINE_PIPELINES
    except ImportError:
        line_pref = []
    runs, iters = _read(out_dir, 'runs.csv'), _read(out_dir, 'iters.csv')
    res, sweep = _read(out_dir, 'resources.csv'), _read(out_dir, 'sweep.csv')
    noise, hw = _read(out_dir, 'noise.csv'), _read(out_dir, 'hardware.csv')
    title = exp.get('name', os.path.basename(os.path.abspath(out_dir)))
    parts = ['<h1>' + html.escape(title) + '</h1>']
    if exp.get('params'):
        parts.append("<p class='note'>" + html.escape(_config_line(exp, runs)) + '</p>')
    sec = [0]

    def h2(text):
        sec[0] += 1
        parts.append('<h2>' + str(sec[0]) + '. ' + text + '</h2>')

    if runs is not None and len(runs):
        runs['structure'] = runs['structure'].astype(str)
        datasets = _order(runs.dataset, ['iris', 'wine'])
        structures = _order(runs.structure, STRUCTS)
        pref = exp.get('params', {})
        pref = (pref[0] if isinstance(pref, list) and pref else pref).get('pipeline', []) if pref else []
        pipes = [p for p in pref if p in set(runs.pipeline)] + [p for p in dict.fromkeys(runs.pipeline) if p not in pref]
        pipes = [p for p in pipes if p not in CLASSICAL] + [p for p in pipes if p in CLASSICAL]
        n_seeds = runs.seed.nunique()
        multi_backend = runs.backend.nunique() > 1
        multi_budget = 'shots_base' in runs and runs.shots_base.nunique() > 1
        by = ['dataset', 'structure'] + (['backend'] if multi_backend else []) + (['shots_base'] if multi_budget else [])
        cmp = compare(runs, MAIN_METRICS + (['tvd_mean'] if 'tvd_mean' in runs else []), baseline=baseline, by=tuple(by))
        _save_table(cmp, out_dir, 'compare')
        rep = 'n = ' + str(n_seeds) + ' hạt giống; mỗi hạt giống là một lần chạy trọn từ cùng tâm k-means++ cho mọi pipeline'
        if not multi_backend and not multi_budget:
            res_all = res if res is not None else _sibling(out_dir, 'resources.csv')
            if res_all is not None:
                res_all = res_all[res_all.dataset.isin(datasets) & res_all.pipeline.isin(pipes)].copy()
                res_all['structure'] = res_all['structure'].astype(str)
            sc = scorecard_frame(cmp, res_all, baseline)
            _save_table(sc, out_dir, 'scorecard')
            h2('Bảng điểm: mỗi hướng hơn, kém pipeline gốc ở chỉ tiêu nào')
            parts.append("<p class='note'>Mỗi ô là thay đổi tương đối của trung vị so với pipeline gốc, quy về hướng "
                         '"dương = tốt hơn" (tổng shot giảm 80% hiện +80%). Xanh = tốt hơn, đỏ = kém hơn; ô xám ghi n.s. là '
                         'khác biệt không có ý nghĩa thống kê (Wilcoxon ghép cặp theo hạt giống, hiệu chỉnh Holm trong '
                         'mỗi cấu trúc, α = 0,05). Qubit, CX, độ sâu là số xác định của một mạch (lấy từ thí nghiệm '
                         'resources) nên không cần kiểm định. Hàng k-Means là mốc cổ điển (không dùng shot).</p>')
            for ds in datasets:
                b64 = chart_scorecard(sc, ds, pipes, structures, os.path.join(fig_dir, 'scorecard_' + ds + '.png'), baseline)
                parts.append(_figure(b64, 'Bảng điểm ' + ds, 'Bảng điểm ' + ds.upper() + '. ' + rep + '. Cột '
                                     '"Trần (shot ∞)" là độ đúng của chính luật quyết định khi số shot vô hạn; "Lỗi lấy mẫu" '
                                     'là tỉ lệ bản ghi có nhãn khác quyết định ở shot vô hạn. Số trong ô: tables/scorecard.csv.'))
        h2('Bảng số liệu chính (trung vị [IQR] qua các hạt giống)')
        parts.append("<p class='note'>▲ / ▼: tốt hơn / kém hơn pipeline gốc có ý nghĩa thống kê (Holm, α = 0,05). "
                     'SSE và ARI tính trên dữ liệu z-score đầy đủ, so với k-Means cổ điển hội tụ hẳn từ cùng tâm k-means++. '
                     'Đủ mọi cột (p, khoảng tin cậy bootstrap, thắng/hoà/thua): tables/compare.csv.</p>')
        for key, t in main_tables(runs, cmp, baseline, tuple(by), pipes).items():
            name = '_'.join(str(k).replace(':', '') for k in key)
            _save_table(t, out_dir, 'main_' + name)
            parts.append('<h3>' + html.escape(' · '.join(str(k).upper() if i == 0 else str(k) for i, k in enumerate(key)))
                         + '</h3>' + _df_html(t))
        if not multi_backend and not multi_budget:
            h2('Chất lượng phân cụm')
            for m in ('sse_ratio', 'assign_acc_mean', 'ceiling_first', 'ari_km', 'vmeasure_truth'):
                if m not in runs:
                    continue
                b64 = chart_strip(runs, m, pipes, structures, datasets, os.path.join(fig_dir, 'strip_' + m + '.png'),
                                  baseline=baseline)
                parts.append('<h3>' + LABELS_VI.get(m, m) + '</h3>' + _figure(
                    b64, m, 'Chấm nhỏ = một hạt giống, vạch dọc = trung vị, đoạn ngang = khoảng tứ phân vị; ' + rep + '. '
                    'Pipeline gốc màu đen, k-Means cổ điển màu xám, các hướng cải tiến màu xanh.'))
            h2('Chi phí lượng tử: shot, số mạch, tỉ lệ shot hữu ích')
            qp = [p for p in pipes if p not in CLASSICAL]
            q = runs[runs.pipeline.isin(qp)]
            for m, lg in (('shots_total', True), ('circuits_total', True), ('useful_fraction', False)):
                b64 = chart_strip(q, m, qp, structures, datasets, os.path.join(fig_dir, 'strip_' + m + '.png'), log=lg,
                                  baseline=baseline)
                parts.append('<h3>' + LABELS_VI.get(m, m) + '</h3>' + _figure(
                    b64, m, 'Cộng dồn cả lần chạy (tối đa max_iterations vòng); ' + rep + '. "Shot hữu ích" = tỉ lệ shot '
                    'rơi vào một ô (bản ghi, tâm) có nghĩa và qua hậu chọn r = 1.'))
            if iters is not None and len(iters):
                h2('Hội tụ: SSE theo vòng lặp')
                iters['structure'] = iters['structure'].astype(str)
                lp = [p for p in (line_pref or pipes) if p in set(iters.pipeline)][:8]
                it = iters[iters.pipeline.isin(lp + ['kmeans'])]
                last = it[~it.pipeline.isin(CLASSICAL)].groupby(['dataset', 'structure', 'pipeline', 'seed']).sse_iter.last(
                ).groupby(['dataset', 'structure', 'pipeline']).median()
                med = {k: last.loc[k] for k in last.index.droplevel(2).unique()}
                b64 = chart_lines(it, 'iter', 'sse_iter', [p for p in lp + ['kmeans'] if p in set(it.pipeline)],
                                  os.path.join(fig_dir, 'convergence.png'), 'Vòng lặp', 'SSE (z-score)',
                                  'SSE sau vòng cuối thấp nhất trong các pipeline lượng tử: ' + _best_by_panel(med, 'lower'),
                                  baseline=baseline)
                parts.append(_figure(b64, 'hội tụ', 'Trung vị SSE qua ' + str(n_seeds) + ' hạt giống tại mỗi vòng; '
                                     'lần chạy dừng sớm không đóng góp vào các vòng sau. Đường đứt = k-Means cổ điển '
                                     '(sklearn, cùng tâm đầu).'))
        if multi_budget:
            h2('Đường Pareto: chất lượng theo tổng shot')
            bp = [p for p in (line_pref or pipes) if p in set(runs.pipeline)][:8]
            b64 = chart_pareto(runs, bp, os.path.join(fig_dir, 'pareto.png'), baseline)
            parts.append(_figure(b64, 'pareto', 'Mỗi điểm một mức shot mỗi cặp (' + ', '.join(
                str(v) for v in sorted(runs.shots_base.unique())) + '); trung vị qua ' + str(n_seeds)
                + ' hạt giống. Càng sang trái và càng sát 1 càng tốt.'))
        if multi_backend:
            h2('Đối chiếu backend: mạch Qiskit trên Aer so với backend exact')
            parts.append("<p class='note'>Cùng cấu hình, cùng hạt giống, cùng tâm k-means++; chỉ khác nơi chạy. Hai "
                         'backend lấy mẫu độc lập nên chênh lệch từng cặp là nhiễu lấy mẫu; điều cần thấy là các điểm '
                         'nằm quanh đường chéo và trung vị hai bên gần nhau.</p>')
            for m in ('assign_acc_mean', 'sse_ratio'):
                b64 = chart_agreement(runs, m, os.path.join(fig_dir, 'agree_' + m + '.png'))
                parts.append(_figure(b64, 'agree ' + m, 'Mỗi chấm một lần chạy (dữ liệu, cấu trúc, pipeline, hạt '
                                     'giống); đường chấm = y = x.'))
            agg = runs[~runs.pipeline.isin(CLASSICAL)].groupby(['dataset', 'structure', 'pipeline', 'backend'])[
                [c for c in ('assign_acc_mean', 'sse_ratio', 'tvd_mean', 'wall_s') if c in runs]].median().unstack('backend')
            agg.columns = [a + ' · ' + b for a, b in agg.columns]
            agg = agg.reset_index().round(4)
            _save_table(agg, out_dir, 'backend_agreement')
            parts.append(_df_html(agg))
    if res is not None and len(res):
        res['structure'] = res['structure'].astype(str)
        h2('Tài nguyên của một mạch')
        parts.append("<p class='note'>Biên dịch về tập cổng rx, ry, rz, p, cx ở mức tối ưu 1 như Bảng 6 của bài; số cổng "
                     'không tính phép đo và barrier. qM:k tính cho một lô M1 bản ghi. Cột twoq_isa: số cổng hai qubit sau '
                     'khi định tuyến lên thiết bị giả (bỏ trống khi mạch quá lớn); success_est: tích (1 − lỗi) qua mọi '
                     'cổng và phép đo, ước lượng thô xác suất không có lỗi.</p>')
        rp, seen = [], set()
        for p in dict.fromkeys(res.pipeline):
            sig = tuple(res[res.pipeline == p].sort_values(['dataset', 'structure'])[['qubits', 'cx', 'depth']].values.ravel())
            if sig not in seen:
                seen.add(sig)
                rp.append(p)
        same = [p for p in dict.fromkeys(res.pipeline) if p not in rp]
        for m, lg in (('qubits', False), ('cx', True), ('depth', True)):
            b64 = chart_resource_dots(res, m, rp, os.path.join(fig_dir, 'res_' + m + '.png'), log=lg, baseline=baseline)
            parts.append(_figure(b64, m, 'Một mạch đại diện cho mỗi (dữ liệu, cấu trúc, pipeline). '
                                 + ('Không vẽ ' + ', '.join(same) + ' vì dùng đúng mạch của một pipeline đã vẽ. ' if same else '')
                                 + 'Số đầy đủ ở bảng dưới.'))
        cols = [c for c in ['dataset', 'structure', 'pipeline', 'M1', 'qubits', 'gates_hl', 'depth_hl', 'gates', 'cx', 'depth',
                            'circuits_per_iter', 'shots_per_circuit', 'useful_prob', 'twoq_isa', 'depth_isa',
                            'success_est'] if c in res]
        t = res[cols].copy()
        _save_table(t, out_dir, 'resources')
        parts.append(_df_html(t.round(4)))
        t6 = res[(res.dataset == 'iris') & (res.pipeline == baseline)]
        if len(t6):
            rows6 = []
            for _, r in t6.iterrows():
                pp = PAPER_TABLE6.get(r['structure'], {})
                m1 = r.get('M1')
                rows6.append({'cấu trúc': r['structure'], 'M1': '–' if m1 != m1 or m1 is None else int(m1), 'qubit (bài / mã này)': str(pp.get('qubits', '–')) + ' / ' + str(r['qubits']),
                              'cổng sau biên dịch (bài / mã này)': str(pp.get('gates', '–')) + ' / ' + str(r['gates']),
                              'độ sâu sau biên dịch (bài / mã này)': str(pp.get('depth', '–')) + ' / ' + str(r['depth']),
                              'shot mỗi mạch (bài / mã này)': str(pp.get('shots_per_circuit', '–')) + ' / ' + str(r['shots_per_circuit'])})
            t6 = pd.DataFrame(rows6)
            _save_table(t6, out_dir, 'table6_paper_vs_code')
            parts.append("<h3>Đối chiếu Bảng 6 của bài (IRIS, K = 3)</h3><p class='note'>Bài dùng Qiskit 0.39; mã này "
                         'dùng Qiskit 2.x với mcry chế độ basic như bài. Số qubit và shot phải trùng; số cổng và độ sâu '
                         'sau biên dịch phụ thuộc phiên bản bộ biên dịch nên chỉ cần cùng bậc.</p>' + _df_html(t6))
    if sweep is not None and len(sweep):
        sweep['structure'] = sweep['structure'].astype(str)
        h2('Độ đúng của bước gán theo số shot (một bước gán, tâm cố định)')
        parts.append("<p class='note'>T99 = số shot trên mỗi bản ghi nhỏ nhất mà từ mức đó trở lên trung vị độ đúng ≥ 0,99; "
                     '"–" = không đạt ở mọi mức đã quét (bị trần của luật quyết định chặn).</p>')
        sp = [p for p in (line_pref or list(dict.fromkeys(sweep.pipeline))) if p in set(sweep.pipeline)][:8]
        for cname in dict.fromkeys(sweep.centroids):
            g = sweep[sweep.centroids == cname]
            med = g.groupby(['dataset', 'structure', 'pipeline', 'shots_base']).agg(
                spr=('shots_per_record', 'median'), accuracy=('accuracy', 'median'), ceiling=('ceiling', 'median')).reset_index()
            t99 = []
            for (ds, st, p), gg in med.groupby(['dataset', 'structure', 'pipeline']):
                gg = gg.sort_values('spr')
                ok = gg.accuracy.values >= 0.99
                val = next((gg.spr.values[k] for k in range(len(ok)) if ok[k:].all()), np.nan)
                t99.append({'tâm': cname, 'dataset': ds, 'structure': st, 'pipeline': p, 'T99_shot_mỗi_bản_ghi': val,
                            'độ_đúng_ở_mức_cao_nhất': gg.accuracy.values[-1], 'trần_shot_vô_hạn': gg.ceiling.values[-1]})
            t99 = pd.DataFrame(t99)
            reach = t99.groupby('pipeline')['T99_shot_mỗi_bản_ghi'].apply(lambda s: s.notna().sum())
            n_cells = t99.groupby('pipeline').size().max()
            never = [p for p in sp if reach.get(p, 0) == 0]
            allr = [p for p in sp if reach.get(p, 0) == n_cells]
            head = ('Đạt 99% gán đúng ở mọi ô: ' + (', '.join(allr) or 'không có') + '; không đạt ở ô nào: '
                    + (', '.join(never) or 'không có'))
            b64 = chart_lines(med.rename(columns={'spr': 'shots_per_record'}), 'shots_per_record', 'accuracy', sp,
                              os.path.join(fig_dir, 'sweep_' + cname.replace('++', 'pp') + '.png'),
                              'Shot trên mỗi bản ghi (log)', 'Gán đúng (trung vị)', head, logx=True, hline=0.99,
                              baseline=baseline)
            parts.append('<h3>Tâm: ' + html.escape(cname) + '</h3>' + _figure(
                b64, 'sweep', 'Trung vị qua ' + str(g.seed.nunique()) + ' hạt giống; tâm cố định (' + cname + '); đường chấm '
                '= 0,99. Mức shot mỗi cặp: ' + ', '.join(str(v) for v in sorted(g.shots_base.unique())) + '.'))
            _save_table(t99, out_dir, 't99_' + cname.replace('++', 'pp'))
            parts.append(_df_html(t99.round(4)))
    if noise is not None and len(noise):
        noise['structure'] = noise['structure'].astype(str)
        h2('Độ bền với nhiễu (một bước gán, tập con bản ghi phân tầng)')
        parts.append("<p class='note'>Mỗi ô: trung vị độ gán đúng so với gán chính xác (cùng tâm) qua các hạt giống. "
                     'TVD = khoảng cách biến phân toàn phần giữa số đếm đo được và phân bố lý tưởng của cùng mạch.</p>')
        npipes = list(dict.fromkeys(noise.pipeline))
        levels = list(dict.fromkeys(noise.noise))
        for ds in _order(noise.dataset, ['iris', 'wine']):
            b64 = chart_noise_heatmap(noise, ds, npipes, levels, os.path.join(fig_dir, 'noise_' + ds + '.png'))
            parts.append(_figure(b64, 'noise ' + ds, 'n = ' + str(noise.seed.nunique()) + ' hạt giống × '
                                 + str(int(noise.n_records.median())) + ' bản ghi; số trong ô là trung vị độ gán đúng.'))
        t = noise.groupby(['dataset', 'structure', 'noise', 'pipeline'], sort=False).agg(
            accuracy=('accuracy', 'median'), ceiling=('ceiling', 'median'), tvd=('tvd', 'median'),
            shots=('shots', 'median')).reset_index()
        _save_table(t, out_dir, 'noise')
        parts.append(_df_html(t.round(4)))
    if hw is not None and len(hw):
        h2('Phần cứng IBM')
        parts.append("<p class='note'>status = dry_run: chỉ biên dịch lên thiết bị và ước tính thời gian QPU "
                     '(qpu_seconds_est ≈ 2 s mỗi job + 0,35 ms mỗi shot), chưa gửi job. status = ok: đã chạy thật; '
                     'cột jobs ghi mã job và thời gian QPU đã dùng.</p>')
        _save_table(hw, out_dir, 'hardware')
        parts.append(_df_html(hw.round(4)))
    h2('Cách đọc các chỉ tiêu')
    parts.append("<ul class='note'>" + ''.join(
        '<li><b>' + html.escape(LABELS_VI.get(k, k)) + '</b> (<code>' + k + '</code>, '
        + ('càng cao càng tốt' if v == 'higher' else 'càng thấp càng tốt') + ')</li>'
        for k, v in BETTER.items() if k in LABELS_VI) + '</ul>')
    page = ("<!doctype html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width,initial-scale=1'><title>" + html.escape(title) + '</title><style>' + CSS
            + '</style></head><body><main>' + '\n'.join(parts) + '</main></body></html>')
    path = os.path.join(out_dir, 'report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(page)
    return path


def render_index(root):
    """results/index.html: dẫn tới report.html của từng thí nghiệm."""
    items = []
    for d in sorted(glob.glob(os.path.join(root, '*', 'report.html'))):
        sub = os.path.basename(os.path.dirname(d))
        name = sub
        cfg = os.path.join(os.path.dirname(d), 'config_used.json')
        if os.path.exists(cfg):
            with open(cfg, encoding='utf-8') as f:
                name = json.load(f).get('name', sub)
        items.append("<li><a href='" + sub + "/report.html'>" + html.escape(name) + '</a> <span class="note">(' + sub + ')</span></li>')
    page = ("<!doctype html><html lang='vi'><head><meta charset='utf-8'><title>Kết quả q-k-Means</title><style>" + CSS
            + '</style></head><body><main><h1>Kết quả q-k-Means: pipeline gốc, các hướng cải tiến và k-Means</h1><ul>'
            + ''.join(items) + '</ul></main></body></html>')
    path = os.path.join(root, 'index.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(page)
    return path
