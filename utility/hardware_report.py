"""Bảng, biểu đồ và report.html của hardware.py: cùng các mạch trên giả lập lý tưởng, giả lập nhiễu và máy thật.

Đọc step.csv (một bước gán) và full.csv (trọn thuật toán) trong thư mục kết quả; ghi:
    tables/so_sanh_<bộ dữ liệu>.csv, .md      gán đúng, sai số q, TVD của từng nơi chạy, đặt cạnh nhau (mỗi số bản ghi
                                              và mức shot một nhóm hàng)
    tables/tai_nguyen_<bộ dữ liệu>.csv, .md   shot, mạch, số vòng gửi, cổng 2 qubit, độ sâu
    tables/tron_thuat_toan.csv, .md           kết quả --full (nếu có)
    tables/hieu_chuan.csv, .md                lỗi đọc từng qubit, lỗi cz từng cặp đo ngay trước khi chạy (Quantum Inspire)
    figures/sai_so_q_<bộ dữ liệu>.png, figures/gan_dung_<bộ dữ liệu>.png, figures/ari_<bộ dữ liệu>.png (--full)
"""
import glob
import html
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from utility.report import BASE_COLOR, CSS, GRID, INK, INK2, PALETTE, STRUCTS, SURF, WIDTH, _df_html, _figure
from utility.report import _order, _save, _save_table, _suptitle, render_index

IDEAL, EMULATORS = 'exact', ('Fake', 'QX')


def env_label(env):
    if env == IDEAL:
        return 'Lý tưởng'
    return ('Giả lập ' if env.startswith(EMULATORS) else 'Máy thật ') + env


def _envs(values):
    """Thứ tự cột: lý tưởng, các thiết bị giả, các máy thật."""
    v = sorted(set(values))
    return [e for e in v if e == IDEAL] + [e for e in v if e.startswith(EMULATORS)] + \
           [e for e in v if e != IDEAL and not e.startswith(EMULATORS)]


def _vn(x, nd=3):
    return '–' if x != x else (('%.' + str(nd) + 'f') % x).replace('.', ',')


def _configs(d):
    """Tách step.csv hoặc full.csv của một bộ dữ liệu theo cấu hình (số bản ghi, shot mỗi cặp, M1), cấu hình chạy ở nhiều nơi nhất
    đứng trước. Trong mỗi ô (cấu trúc, pipeline) chỉ giữ các hạt giống có ở mọi nơi chạy: các cột luôn cùng mạch."""
    out = []
    for (n, base), g in d.groupby(['n_records', 'shots_base']):
        for M1 in sorted(set(g[g.structure == 'qM:k'].M1)) or [None]:
            c, cells = g if M1 is None else g[(g.structure != 'qM:k') | (g.M1 == M1)], []
            for _, x in c.groupby(['structure', 'pipeline']):
                common = set.intersection(*[set(e.seed) for _, e in x.groupby('env')])
                cells.append(x[x.seed.isin(common)] if common else x)
            out.append((int(n), int(base), M1, pd.concat(cells)))
    return sorted(out, key=lambda t: (-t[3].env.nunique(), -t[0], -t[1], t[2] or 0))


def _suffix(k, n, base, M1):
    """Đuôi tên file ảnh; cấu hình đầu tiên không có đuôi."""
    return '' if k == 0 else '_' + str(n) + 'x' + str(base) + ('' if M1 is None else '_M1_' + str(M1))


def _wide(df, metrics, pipes):
    """Hàng: cấu trúc, pipeline. Cột: chỉ tiêu x nơi chạy (trung bình qua hạt giống)."""
    out = []
    for st in _order(df.structure, STRUCTS):
        for p in pipes:
            g = df[(df.structure == st) & (df.pipeline == p)]
            if not len(g):
                continue
            row = {'Bản ghi': int(g.n_records.max()), 'Shot mỗi cặp': int(g.shots_base.max()), 'Cấu trúc': st, 'Pipeline': p}
            for key, name in metrics:
                for e in _envs(df.env):
                    v = g[g.env == e][key].astype(float)
                    row[name + ' · ' + env_label(e)] = v.mean() if len(v) else np.nan
            out.append(row)
    return pd.DataFrame(out)


def _dots(df, metric, pipes, path, xlabel, title, log=False, ceiling=False):
    """Mỗi cấu trúc một bảng con, mỗi pipeline một hàng, mỗi nơi chạy một ký hiệu."""
    envs, structs = _envs(df.env), _order(df.structure, STRUCTS)
    marks, k = {}, 0
    for e in envs:
        if e == IDEAL:
            marks[e] = dict(marker='o', facecolor=SURF, edgecolor=INK2, s=20, zorder=3)
        else:
            marks[e] = dict(marker='s' if e.startswith(EMULATORS) else 'D', facecolor=PALETTE[k], edgecolor=SURF, s=24,
                            zorder=4 + k)
            k += 1
    fig, axes = plt.subplots(1, len(structs), figsize=(WIDTH, 0.25 * len(pipes) + 0.8), sharey=True, sharex=True,
                             squeeze=False)
    lift = np.linspace(-0.26, 0.26, len(envs)) if len(envs) > 1 else [0.0]      # so le theo nơi chạy để không che nhau
    for ax, st in zip(axes[0], structs):
        for y, p in enumerate(pipes):
            g = df[(df.structure == st) & (df.pipeline == p)]
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color=GRID, alpha=0.45, lw=0, zorder=0)
            for e, dy in zip(envs, lift):
                v = g[g.env == e][metric].astype(float).mean()
                if v == v:
                    ax.scatter(v, y + dy, linewidths=0.9, **marks[e])
            if ceiling and len(g):
                c = g.ceiling.mean()
                ax.plot([c, c], [y - 0.42, y + 0.42], color=INK, lw=1.1, zorder=2)
        ax.set_title(st)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    ax0 = axes[0][0]
    ax0.set_yticks(range(len(pipes)), pipes)
    for t, p in zip(ax0.get_yticklabels(), pipes):
        t.set_color(BASE_COLOR if p == 'original' else INK2)
        t.set_fontweight('bold' if p == 'original' else 'regular')
    ax0.set_ylim(len(pipes) - 0.4, -0.6)
    if log:
        ax0.set_xscale('log')
        lo, hi = df[metric].min(), df[metric].max()
        ax0.set_xlim(lo / 1.35, hi * 1.35)
        ax0.xaxis.set_major_locator(FixedLocator([v for v in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0) if lo / 1.35 <= v <= hi * 1.35]))
        ax0.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v).replace('.', ',')))
        ax0.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax0.set_xlim(min(0.0, df[metric].min()) - 0.04, 1.04)
        ax0.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
        ax0.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v).replace('.', ',')))
    fig.tight_layout(w_pad=1.2)
    fig.supxlabel(xlabel, fontsize=9, y=0.0, va='top')
    handles = [plt.scatter([], [], linewidths=0.9, label=env_label(e), **{**marks[e], 'zorder': 1}) for e in envs]
    if ceiling:
        handles.append(plt.Line2D([], [], color=INK, lw=1.1, label='Trần của luật giải mã (shot vô hạn)'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, -0.25 / fig.get_figheight()), ncol=len(handles),
               handletextpad=0.4, columnspacing=1.4)
    _suptitle(fig, title, y=1.0)
    return _save(fig, path)


def _best_worst(df, env, metric, better):
    """Pipeline tốt nhất, kém nhất ở một nơi chạy; chỉ xét pipeline đã có đủ các cấu trúc ở đó."""
    d = df[df.env == env]
    n = d.groupby('pipeline').structure.nunique()
    m = d[d.pipeline.isin(n[n == n.max()].index)].groupby('pipeline')[metric].mean().sort_values(ascending=better == 'lower')
    where = ', trung bình ' + {2: 'hai', 3: 'ba'}[int(n.max())] + ' cấu trúc' if n.max() > 1 else ''
    return m.index[0], m.iloc[0], m.index[-1], m.iloc[-1], where


def render(out_dir):
    step, full = [pd.read_csv(p) if os.path.exists(p) else None
                  for p in (os.path.join(out_dir, 'step.csv'), os.path.join(out_dir, 'full.csv'))]
    if step is None and full is None:
        return None
    from hardware import FULL_PIPELINES, STEP_PIPELINES
    fig_dir = os.path.join(out_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    parts = ['<h1>Cùng các mạch trên giả lập và trên máy lượng tử thật</h1>']
    if step is not None:
        real = [e for e in _envs(step.env) if e != IDEAL and not e.startswith(EMULATORS)]
        if not real:
            parts.append("<p class='note'><b>Chưa có số liệu máy thật.</b> Trang này mới có phần giả lập; chạy "
                         '<code>python hardware.py real</code> để thêm cột máy thật.</p>')
        for ds in _order(step.dataset, ['iris', 'wine']):
            configs, wide, cost = _configs(step[step.dataset == ds]), [], []
            for k, (n, base, M1, d) in enumerate(configs):
                pipes, main_env = _order(d.pipeline, STEP_PIPELINES), _envs(d.env)[-1]
                name = ds + _suffix(k, n, base, M1)
                parts.append('<h2>' + ds.upper() + ', một bước gán, ' + str(n) + ' bản ghi</h2>')
                b = _best_worst(d, main_env, 'q_rmse', 'lower')
                t = (env_label(main_env) + ': sai số q̂ thấp nhất ở ' + b[0] + ' (' + _vn(b[1]) + '), cao nhất ở ' + b[2] + ' ('
                     + _vn(b[3]) + ')' + b[4])
                note = ('n = ' + str(n) + ' bản ghi, ' + str(d.seed.nunique()) + ' hạt giống, tâm k-means++ cố định, ' + str(base)
                        + ' shot mỗi cặp theo luật của bài (D ít hơn)'
                        + ('' if M1 is None else ', qM:k với M1 = ' + str(M1)) + '.')
                parts.append(_figure(_dots(d, 'q_rmse', pipes, os.path.join(fig_dir, 'sai_so_q_' + name + '.png'),
                                           'Sai số (RMSE) của q̂ so với giá trị đúng, thang log; thấp hơn = tốt hơn', t, log=True),
                                     'sai số q ' + name, 'q = ‖μ − x‖²/4 là đại lượng mạch đo. ' + note))
                c = _best_worst(d, main_env, 'accuracy', 'higher')
                t = (env_label(main_env) + ': gán đúng cao nhất ở ' + c[0] + ' (' + _vn(c[1], 2) + '), thấp nhất ở ' + c[2] + ' ('
                     + _vn(c[3], 2) + ')' + c[4])
                parts.append(_figure(_dots(d, 'accuracy', pipes, os.path.join(fig_dir, 'gan_dung_' + name + '.png'),
                                           'Tỉ lệ bản ghi được gán đúng tâm gần nhất; cao hơn = tốt hơn', t, ceiling=True),
                                     'gán đúng ' + name, 'Mỗi bản ghi ứng với ' + _vn(100.0 / (n * d.seed.nunique()), 1)
                                     + ' điểm phần trăm, nên chênh lệch một, hai bản ghi chưa nói lên điều gì. ' + note))
                wide.append(_wide(d, [('accuracy', 'Gán đúng'), ('q_rmse', 'Sai số q'), ('tvd', 'TVD')], pipes))
                parts.append('<h3>Bảng so sánh</h3>' + _df_html(wide[-1].drop(columns=['Bản ghi', 'Shot mỗi cặp']).round(3)))
                cost.append(_wide(d, [('shots', 'Shot'), ('circuits', 'Mạch'), ('rounds', 'Vòng gửi'),
                                      ('twoq_max', 'Cổng 2 qubit'), ('depth_max', 'Độ sâu')], pipes).dropna(axis=1, how='all'))
                parts.append('<h3>Tài nguyên (cổng 2 qubit và độ sâu của mạch lớn nhất, sau biên dịch lên thiết bị)</h3>'
                             + _df_html(cost[-1].drop(columns=['Bản ghi', 'Shot mỗi cặp']).round(0)))
            _save_table(pd.concat(wide, ignore_index=True).round(4), out_dir, 'so_sanh_' + ds)
            _save_table(pd.concat(cost, ignore_index=True), out_dir, 'tai_nguyen_' + ds)
    if full is not None:
        cols = [('env', 'Nơi chạy'), ('dataset', 'Dữ liệu'), ('structure', 'Cấu trúc'), ('M1', 'M1'), ('pipeline', 'Pipeline'),
                ('seed', 'Hạt giống'), ('shots_base', 'Shot mỗi cặp'), ('sse_ratio', 'SSE / SSE k-Means'), ('ari_km', 'ARI với k-Means'),
                ('assign_acc_mean', 'Gán đúng (TB)'), ('vmeasure_truth', 'V-measure'), ('iterations', 'Số vòng'),
                ('shots_total', 'Tổng shot'), ('circuits_total', 'Tổng mạch')]
        t = full.copy()
        t['_e'] = [_envs(full.env).index(e) for e in t.env]
        every = _order(full.pipeline, list(dict.fromkeys(STEP_PIPELINES + FULL_PIPELINES)))
        t['_p'] = [every.index(p) for p in t.pipeline]
        t = t.sort_values(['dataset', 'structure', '_p', 'seed', '_e'])[[c for c, _ in cols]].rename(columns=dict(cols))
        t['Nơi chạy'] = [env_label(e) for e in t['Nơi chạy']]
        _save_table(t.round(4), out_dir, 'tron_thuat_toan')
        parts.append('<h2>Trọn thuật toán (--full)</h2>')
        for ds in _order(full.dataset, ['iris', 'wine']):
            for k, (n, base, M1, d) in enumerate(_configs(full[full.dataset == ds])):
                main_env, name = _envs(d.env)[-1], ds + _suffix(k, n, base, M1)
                b = _best_worst(d, main_env, 'ari_km', 'higher')
                t_ari = (env_label(main_env) + ': khớp k-Means nhất là ' + b[0] + ' (' + _vn(b[1], 2) + '), kém nhất là ' + b[2] + ' ('
                         + _vn(b[3], 2) + ')' + b[4])
                parts.append(_figure(_dots(d, 'ari_km', _order(d.pipeline, every), os.path.join(fig_dir, 'ari_' + name + '.png'),
                                           'ARI giữa nhãn cuối và nhãn của k-Means hội tụ; cao hơn = tốt hơn', t_ari),
                                     'ARI ' + name, ds.upper() + ', ' + str(n) + ' bản ghi, ' + str(d.seed.nunique())
                                     + ' hạt giống, ' + str(base) + ' shot mỗi cặp' + ('' if M1 is None else ', qM:k với M1 = ' + str(M1))
                                     + '. ARI = 1: ra đúng cách phân cụm của k-Means; 0: như chia ngẫu nhiên.'))
        parts.append(_df_html(t.round(3)))
    jobs, chips = [], []
    for p in sorted(glob.glob(os.path.join(out_dir, '*', 'jobs.json'))):
        with open(p, encoding='utf-8') as f:
            saved = json.load(f)
            for c in saved.get('calibration', []):
                where = {'Máy': os.path.basename(os.path.dirname(p)), 'Đo lúc': c['time']}
                chips += [{**where, 'Vị trí': 'qubit ' + str(q), '0 đọc thành 1 (%)': 100 * a, '1 đọc thành 0 (%)': 100 * b}
                          for q, (a, b) in enumerate(zip(c['p01'], c['p10']))]
                chips += [{**where, 'Vị trí': 'cặp ' + '-'.join(map(str, e)), 'Lỗi cz (%)': 100 * v} for e, v in c['cz']]
            for j in saved['jobs']:
                jobs.append({'Máy': os.path.basename(os.path.dirname(p)), 'Mã job': j['job_id'], 'Nội dung': j['what'],
                             'Mạch': j['circuits'], 'Shot mỗi mạch': j['shots_per_circuit'], 'QPU ước tính (s)': j['qpu_seconds_est'],
                             'QPU thật (s)': j.get('qpu_seconds'), 'Trạng thái': j['status'], 'Gửi lúc': j['sent_at']})
    if chips:
        t = pd.DataFrame(chips).round(2)
        _save_table(t, out_dir, 'hieu_chuan')
        last = t[t['Đo lúc'] == t['Đo lúc'].iloc[-1]]
        q, e = last[last['Vị trí'].str.startswith('qubit')], last[last['Vị trí'].str.startswith('cặp')]
        parts.append('<h2>Hiệu chuẩn ' + html.escape(t['Máy'].iloc[-1] + ', lần cuối ' + t['Đo lúc'].iloc[-1]) + "</h2><p class='note'>Chương trình đo các số "
                     'này ngay trước khi chạy, dùng để đặt mạch vào vùng chip tốt nhất và để RM sửa số đếm. Mọi lần đo nằm ở '
                     'tables/hieu_chuan.csv.</p>' + _df_html(q.drop(columns=['Máy', 'Đo lúc', 'Lỗi cz (%)']))
                     + _df_html(e[['Vị trí', 'Lỗi cz (%)']].sort_values('Lỗi cz (%)')))
    if jobs:
        t = pd.DataFrame(jobs)
        _save_table(t, out_dir, 'job_da_gui')
        fake = all(m.startswith(EMULATORS) for m in t['Máy'])
        parts.append('<h2>' + ('Các lượt đã chạy, chỉ trên giả lập' if fake else 'Các lượt đã gửi lên máy thật') + '</h2>' + _df_html(t))
    parts.append("<h2>Cách đọc</h2><ul class='note'><li><b>Gán đúng</b>: tỉ lệ bản ghi được gán tâm gần nhất trong không gian "
                 'z-score, tức đúng như bước gán của k-Means với cùng tâm.</li><li><b>Trần</b>: gán đúng của chính luật giải mã khi '
                 'shot vô hạn và không nhiễu.</li><li><b>Sai số q</b>: RMSE giữa q̂ = n1/(n0 + n1) và q đúng, trên mọi ô (bản ghi, tâm).'
                 '</li><li><b>TVD</b>: khoảng cách giữa số đếm và phân bố lý tưởng của mạch, 0 là trùng. Cột Lý tưởng cho biết mức chỉ do '
                 'lấy mẫu hữu hạn. RM không đổi số đếm thô nên TVD bằng pipeline không có RM.</li><li>Các pipeline dùng chung mạch '
                 '(original, A, RM; C, A+C; A+B+C, A+B+C+RM) được giải mã từ cùng một dãy shot, nên khác biệt giữa chúng chỉ do cách '
                 'giải mã.</li></ul>')
    path = os.path.join(out_dir, 'report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write("<!doctype html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
                "initial-scale=1'><title>" + html.escape('Giả lập và máy lượng tử thật') + '</title><style>' + CSS
                + '</style></head><body><main>' + '\n'.join(parts) + '</main></body></html>')
    render_index(os.path.dirname(os.path.abspath(out_dir)))
    return path
