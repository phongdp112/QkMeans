"""Chạy thí nghiệm (tương ứng test.py của code gốc).

Mỗi thí nghiệm là một dict trong config.EXPERIMENTS. 'params' giống params của test.py: khoá -> danh sách
giá trị, chạy mọi tổ hợp (itertools.product); 'params' cũng có thể là danh sách nhiều dict như vậy.

    grid        chạy trọn thuật toán: bộ dữ liệu x cấu trúc x pipeline x hạt giống (x backend, x shots_base)
                -> runs.csv (một hàng một lần chạy), iters.csv (một hàng một vòng lặp)
    shot_sweep  một bước gán ở tâm cố định, quét số shot mỗi cặp                       -> sweep.csv
    noise       một bước gán dưới mô hình nhiễu Aer và thiết bị IBM giả                -> noise.csv
    resources   tài nguyên một mạch (qubit, cổng, CX, độ sâu, cổng 2 qubit trên thiết bị) -> resources.csv
    ibm         một bước gán trên máy IBM thật (mặc định dry run: chỉ ước tính)        -> hardware.csv

Công bằng: trong một thí nghiệm mọi pipeline dùng cùng dữ liệu, cùng tiền xử lý, cùng tâm k-means++
cho mỗi hạt giống (classical.reference), cùng luật dừng, cùng max_iterations, cùng luật shot, cùng backend.
"""
import copy
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config
from QKmeans import QKmeans, full_conf, parse_pipeline
from backend import DryRun, cell_counts, exact_probs
from classical import DeltaKmeans, Kmeans, reference
from dataset import Dataset
from utility import measures

CLASSICAL = ('kmeans', 'delta_kmeans')
STRUCT = {1: 'q1:1', 2: 'q1:k', 3: 'qM:k'}
PAPER_BASIS = ['rx', 'ry', 'rz', 'p', 'cx']        # tập cổng của Bảng 6 trong bài
NON_GATES = {'measure', 'barrier'}

_DS, _REF = {}, {}


def get_dataset(name, preprocessing='ISP'):
    key = (name, preprocessing)
    if key not in _DS:
        _DS[key] = Dataset(name, preprocessing)
    return _DS[key]


def get_reference(ds, K, seed):
    key = (ds.dataset_name, ds.preprocessing, K, seed)
    if key not in _REF:
        _REF[key] = reference(ds, K, seed)
    return _REF[key]


def expand(params):
    """Mọi tổ hợp của params (như par_test của test.py)."""
    out = []
    for p in (params if isinstance(params, list) else [params]):
        keys, values = zip(*p.items())
        out += [dict(zip(keys, v)) for v in itertools.product(*values)]
    return out


def initial_centroids(ds, conf, ref):
    """Như test.py: k-means++ trên original_df (mặc định) hoặc lấy ngẫu nhiên K bản ghi."""
    if conf.get('random_init_centroids'):
        return ds.original_df.sample(n=conf.get('K', 3), random_state=conf.get('seed', 123)).values
    return ref['C0']


def _base(conf):
    q = conf.get('quantization', 1)
    return {'dataset': conf['dataset_name'], 'structure': STRUCT[q], 'quantization': q,
            'pipeline': conf.get('pipeline', 'original'), 'seed': conf.get('seed', 123),
            'backend': conf.get('backend', 'exact'), 'preprocessing': conf.get('preprocessing', 'ISP'),
            'shots_base': conf.get('shots_base', 1024)}


# =============================================================================================
# grid: chạy trọn thuật toán
# =============================================================================================
def run_one(conf):
    """Một lần chạy của một pipeline -> (hàng của runs.csv, các hàng của iters.csv)."""
    ds = get_dataset(conf['dataset_name'], conf.get('preprocessing', 'ISP'))
    K, seed = conf.get('K', 3), conf.get('seed', 123)
    ref = get_reference(ds, K, seed)
    C0 = initial_centroids(ds, conf, ref)
    base = _base(conf)
    t0 = time.time()
    pipe = base['pipeline']
    if pipe == 'kmeans':
        algo = Kmeans(ds, full_conf(conf))
    elif pipe == 'delta_kmeans':
        algo = DeltaKmeans(ds, {**full_conf(conf), 'delta': conf.get('delta', 0.0)}, seed)
    else:
        algo = QKmeans(ds, conf)
    algo.run(C0)
    row = {**base, **algo.summary(ref), 'wall_s': time.time() - t0}
    if pipe not in CLASSICAL:
        row['backend_name'] = algo.backend.name
    iters = [{**base, **r} for r in algo.iteration_rows()]
    return row, iters


def _map(fn, tasks, n_processes, log, label):
    out, t0 = [], time.time()
    step = max(1, len(tasks) // 20)
    if n_processes > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_processes) as ex:
            for k, r in enumerate(ex.map(fn, tasks, chunksize=2), 1):
                out.append(r)
                if k % step == 0 or k == len(tasks):
                    log('[' + label + '] ' + str(k) + '/' + str(len(tasks)) + ' (' + str(round(time.time() - t0)) + 's)')
    else:
        for k, t in enumerate(tasks, 1):
            out.append(fn(t))
            if k % step == 0 or k == len(tasks):
                log('[' + label + '] ' + str(k) + '/' + str(len(tasks)) + ' (' + str(round(time.time() - t0)) + 's)')
    return out


def par_test(params, out_dir, n_processes=1, log=print, tag='grid'):
    """Chạy mọi tổ hợp của params. k-Means cổ điển chỉ chạy một lần cho mỗi (dữ liệu, hạt giống) rồi
    nhân bản sang mọi cấu trúc và backend để đứng cạnh các pipeline lượng tử trong bảng."""
    confs = expand(params)
    tasks, seen = [], set()
    for c in confs:
        if c.get('pipeline') in CLASSICAL:
            key = (c['dataset_name'], c.get('preprocessing'), c.get('K'), c.get('seed'), c['pipeline'],
                   c.get('max_iterations'), c.get('sc_tresh'), c.get('delta'), c.get('shots_base'))
            if key in seen:
                continue
            seen.add(key)
        tasks.append(c)
    # chạy việc nặng trước để các tiến trình kết thúc gần cùng lúc
    tasks.sort(key=lambda c: (c.get('backend') != 'exact', c['dataset_name'] == 'wine'), reverse=True)
    results = _map(run_one, tasks, n_processes, log, tag)
    rows, iters = [], []
    for row, it in results:
        if row['pipeline'] in CLASSICAL:
            same = [c for c in confs if c['pipeline'] == row['pipeline'] and c['dataset_name'] == row['dataset']
                    and c.get('seed') == row['seed'] and c.get('shots_base', 1024) == row['shots_base']]
            for q, b in dict.fromkeys((c.get('quantization', 1), c.get('backend', 'exact')) for c in same):
                extra = {'quantization': q, 'structure': STRUCT[q], 'backend': b}
                rows.append({**row, **extra})
                iters += [{**r, **extra} for r in it]
        else:
            rows.append(row)
            iters += it
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_dir, 'runs.csv'), index=False)
    pd.DataFrame(iters).to_csv(os.path.join(out_dir, 'iters.csv'), index=False)
    return runs


# =============================================================================================
# Một bước gán (shot_sweep, noise, ibm)
# =============================================================================================
def stratified(y, n, seed):
    """n chỉ số bản ghi chia đều theo lớp thật (tập con cho thí nghiệm nhiễu và phần cứng)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per = [n // len(classes) + (1 if k < n % len(classes) else 0) for k in range(len(classes))]
    idx = [rng.choice(np.flatnonzero(y == c), size=min(m, int((y == c).sum())), replace=False)
           for c, m in zip(classes, per)]
    return np.sort(np.concatenate(idx))


def one_step(ds, conf, C, records=None, record_counts=False):
    """Một bước gán với tâm C (không gian z-score). Trả về dict chỉ tiêu (độ đúng so với gán chính xác,
    trần ở shot vô hạn, lỗi do lấy mẫu, shot, mạch, TVD của số đếm so với phân bố lý tưởng)."""
    qk = QKmeans(ds, conf)
    qk.prepare(C, records=records)
    if record_counts:
        qk.recorder = []
    exact = measures.sq_dists(qk.Z, C).argmin(axis=1)
    lab_c, _ = qk.assign_fixed(qk.X, qk.centroids, qk.records_norm, qk.centroids_norm, expected=True)
    t0 = time.time()
    st = qk.assignment()
    lab = np.asarray(qk.cluster_assignment)
    out = {'accuracy': float((lab == exact).mean()), 'ceiling': float((lab_c == exact).mean()),
           'sampling_err': float((lab != lab_c).mean()), 'shots': st['shots'], 'circuits': st['circuits'],
           'useful_fraction': st['useful'] / max(st['shots'], 1), 'n_records': len(qk.Z),
           'seconds': time.time() - t0, 'backend_name': qk.backend.name}
    if record_counts and qk.recorder:
        out['tvd'] = float(np.mean([measures.tvd(exact_probs(j['layout'], j['records'], j['centroids']), cnt)
                                    for j, cnt in qk.recorder]))
    if qk.backend.log['jobs']:                     # máy IBM thật: mã job và thời gian QPU đã dùng
        out['jobs'] = json.dumps(qk.backend.log['jobs'], default=str)
    return out


def _sweep_task(args):
    conf, levels, cname = args
    ds = get_dataset(conf['dataset_name'], conf.get('preprocessing', 'ISP'))
    ref = get_reference(ds, conf.get('K', 3), conf.get('seed', 123))
    C = ref['C0'] if cname == 'kmeans++' else ref['centroids']
    rows = []
    for lv in levels:
        r = one_step(ds, {**conf, 'shots_base': int(lv)}, C)
        rows.append({**_base(conf), 'shots_base': int(lv), 'centroids': cname,
                     'shots_per_record': r['shots'] / r['n_records'], **r})
    return rows


def run_shot_sweep(exp, out_dir, n_processes=1, log=print):
    tasks = [(c, exp['levels'], cname) for c in expand(exp['params']) for cname in exp['centroids']
             if c['pipeline'] not in CLASSICAL and parse_pipeline(c['pipeline'])['reduction'] is None]
    rows = [r for part in _map(_sweep_task, tasks, n_processes, log, 'shot_sweep') for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'sweep.csv'), index=False)
    return df


def _noise_task(args):
    conf, n_records, extra = args
    ds = get_dataset(conf['dataset_name'], conf.get('preprocessing', 'ISP'))
    ref = get_reference(ds, conf.get('K', 3), conf.get('seed', 123))
    idx = stratified(ds.ground_truth, n_records, conf.get('seed', 123))
    r = one_step(ds, conf, ref['C0'], records=idx, record_counts=True)
    return {**_base(conf), **extra, **r}


def run_noise(exp, out_dir, n_processes=1, log=print):
    tasks = []
    for c in expand(exp['params']):
        if c['pipeline'] in CLASSICAL:
            continue
        for p1, p2, ro in exp['noise_levels']:
            kind = 'aer_noise' if (p1 or p2 or ro) else 'aer'
            tasks.append(({**c, 'backend': kind, 'noise': {'p1': p1, 'p2': p2, 'readout': ro}}, exp['n_records'],
                          {'device': 'aer', 'noise': 'p2=' + str(p2) + ', ro=' + str(ro), 'p1': p1, 'p2': p2,
                           'readout': ro}))
        for dev in exp.get('devices', []):
            tasks.append(({**c, 'backend': 'fake', 'device': dev}, exp['n_records'],
                          {'device': dev, 'noise': dev, 'p1': np.nan, 'p2': np.nan, 'readout': np.nan}))
    rows = _map(_noise_task, tasks, n_processes, log, 'noise')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'noise.csv'), index=False)
    return df


def run_ibm(exp, out_dir, n_processes=1, log=print):
    rows, logs = [], []
    for c in expand(exp['params']):
        if c['pipeline'] in CLASSICAL:
            continue
        ds = get_dataset(c['dataset_name'], c.get('preprocessing', 'ISP'))
        ref = get_reference(ds, c.get('K', 3), c.get('seed', 123))
        idx = stratified(ds.ground_truth, exp.get('n_records', 12), c.get('seed', 123))
        try:
            r = one_step(ds, c, ref['C0'], records=idx, record_counts=True)
            r['status'] = 'ok'
        except DryRun as e:
            r = {**e.args[0], 'status': 'dry_run', 'n_records': len(idx)}
        rows.append({**_base(c), **r})
        logs.append(rows[-1])
        log('[ibm] ' + c['dataset_name'] + ' ' + STRUCT[c['quantization']] + ' ' + c['pipeline'] + ': ' + str(r))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'hardware.csv'), index=False)
    with open(os.path.join(out_dir, 'hardware_log.json'), 'w') as f:
        json.dump(logs, f, indent=1, default=str)
    return df


# =============================================================================================
# Tài nguyên một mạch
# =============================================================================================
def _success_estimate(isa, target):
    """Tích (1 - lỗi) trên mọi cổng và phép đo của mạch đã biên dịch: ước lượng thô 'xác suất không có lỗi'."""
    logp = 0.0
    for ins in isa.data:
        name = ins.operation.name
        if name in ('barrier', 'delay'):
            continue
        qs = tuple(isa.find_bit(q).index for q in ins.qubits)
        try:
            props = target[name].get(qs)
        except KeyError:
            props = None
        err = props.error if props is not None and props.error is not None else 0.0
        logp += np.log1p(-min(err, 0.999))
    return float(np.exp(logp))


def circuit_resources(ds, conf, device=None, isa_max_cx=20000):
    """Tài nguyên của một mạch đại diện cho mỗi (dữ liệu, cấu trúc, pipeline)."""
    from qiskit import transpile

    ref = get_reference(ds, conf.get('K', 3), conf.get('seed', 123))
    qk = QKmeans(ds, conf)
    qk.prepare(ref['C0'])
    X, MU, M, K = qk.X, qk.centroids, len(qk.X), qk.K
    if qk.quantization == 1:
        rec, cen, n_circ = X[:1], MU[:1], M * K
    elif qk.quantization == 2:
        rec, cen, n_circ = X[:1], MU, M
    else:
        rec, cen, n_circ = X[:qk.M1], MU, int(np.ceil(M / qk.M1))
    L = qk.make_layout(len(cen), len(rec))
    job = {'layout': L, 'records': rec, 'centroids': cen, 'shots': qk.shots}
    circ = qk.make_circuit(job)
    hl = {g: n for g, n in circ.count_ops().items() if g not in NON_GATES}
    t = transpile(circ, basis_gates=PAPER_BASIS, optimization_level=1)
    ops = {g: n for g, n in t.count_ops().items() if g not in NON_GATES}
    P = exact_probs(L, rec, cen)
    n0, n1 = cell_counts(P, L)
    out = {**_base(conf), 'qubits': circ.num_qubits, 'gates_hl': int(sum(hl.values())), 'depth_hl': circ.depth(),
           'gates': int(sum(ops.values())), 'cx': int(ops.get('cx', 0)), 'depth': t.depth(), 'measured_bits': L.nbits,
           'circuits_per_iter': n_circ, 'shots_per_circuit': qk.shots, 'shots_per_iter_fixed': n_circ * qk.shots,
           'useful_prob': float((n0 + n1)[:len(rec), :len(cen)].sum()), 'M_working': M, 'D': X.shape[1],
           'M1': qk.M1}
    if device and out['cx'] <= isa_max_cx:
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_ibm_runtime import fake_provider

        be = getattr(fake_provider, device)()
        isa = generate_preset_pass_manager(optimization_level=3, backend=be, seed_transpiler=0).run(circ)
        iops = isa.count_ops()
        out.update({'device': device, 'twoq_isa': int(sum(v for g, v in iops.items() if g in ('cz', 'ecr', 'cx'))),
                    'depth_isa': isa.depth(), 'success_est': _success_estimate(isa, be.target)})
    return out


def _res_task(conf_device):
    conf, device = conf_device
    ds = get_dataset(conf['dataset_name'], conf.get('preprocessing', 'ISP'))
    t0 = time.time()
    r = circuit_resources(ds, conf, device)
    r['transpile_s'] = time.time() - t0
    return r


def run_resources(exp, out_dir, n_processes=1, log=print):
    tasks = [(c, exp.get('device')) for c in expand(exp['params']) if c['pipeline'] not in CLASSICAL]
    rows = _map(_res_task, tasks, n_processes, log, 'resources')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'resources.csv'), index=False)
    return df


# =============================================================================================
RUNNERS = {'grid': lambda e, o, n, log: par_test(e['params'], o, n, log, e.get('name', 'grid')),
           'shot_sweep': run_shot_sweep, 'noise': run_noise, 'resources': run_resources, 'ibm': run_ibm}


def _limit_seeds(params, n):
    if params is None or n is None:
        return params
    if isinstance(params, list):
        return [_limit_seeds(p, n) for p in params]
    return {**params, 'seed': list(params['seed'])[:n]}


def run_experiment(name, out_dir=None, n_processes=1, seeds=None, log=print, render=True):
    """Chạy một thí nghiệm của config.EXPERIMENTS (hoặc một dict cùng dạng) rồi vẽ báo cáo."""
    exp = copy.deepcopy(config.EXPERIMENTS[name] if isinstance(name, str) else name)
    exp['params'] = _limit_seeds(exp['params'], seeds)
    out_dir = out_dir or exp['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config_used.json'), 'w', encoding='utf-8') as f:
        json.dump(exp, f, indent=1, ensure_ascii=False, default=str)
    t0 = time.time()
    RUNNERS[exp['type']](exp, out_dir, n_processes, log)
    log('[' + str(exp.get('name', name)) + '] xong sau ' + str(round(time.time() - t0)) + 's -> ' + out_dir)
    if render:
        from utility.report import render as render_report
        log('báo cáo: ' + render_report(out_dir))
    return out_dir
