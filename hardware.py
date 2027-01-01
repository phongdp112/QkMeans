"""Mọi pipeline trên máy IBM thật, đặt cạnh ĐÚNG các mạch đó trên giả lập, rồi lập bảng so sánh.

    python hardware.py check                          kiểm tra tài khoản IBM: máy dùng được, hàng đợi, phút còn lại
    python hardware.py plan                           đếm mạch, job, ước tính giây QPU (không gửi gì)
    python hardware.py sim                            chạy trên giả lập lý tưởng và giả lập nhiễu FakeKingston
    python hardware.py real --device ibm_kingston     gửi lên máy thật; bị ngắt thì chạy lại đúng lệnh này
    python hardware.py compare                        vẽ lại bảng, biểu đồ, results/hardware/report.html

Mặc định là MỘT BƯỚC GÁN: tâm k-means++ (hạt giống 123), 12 bản ghi chọn đều theo lớp, luật shot của bài
(1024 / K*1024 / K*M1*1024), qM:k với M1 = 2. Thêm --full để chạy trọn thuật toán (nên dùng với hướng E).

Kho shot dùng chung. Nhiều pipeline chạy cùng một mạch và chỉ khác cách giải mã (original, A, RM), hoặc chỉ khác
số shot (D). Mỗi mạch vì vậy chỉ chạy một lần; kết quả từng shot được lưu theo thứ tự đo, và mỗi pipeline đọc dãy
đó từ đầu, đúng số shot của nó. Nhờ vậy các pipeline được so trên cùng dữ liệu đo, và số phút QPU giảm nhiều lần.
Các pipeline chạy song song theo nhịp: mọi mạch đang cần được gom thành một job cho mỗi cấu trúc và mức shot.

Hướng E trong một bước gán: giảm dữ liệu trên cả bộ (32 từ mã, hoặc PCA) rồi chỉ chạy phần ứng với 12 bản ghi.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import threading
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from QKmeans import DEFAULT_CONF, QKmeans, parse_pipeline  # noqa: E402
from backend import Backend, FakeDeviceBackend, IBMBackend, _measure_map, _twoq, exact_probs  # noqa: E402
from dataset import reduce_data  # noqa: E402
from experiments import STRUCT, get_dataset, get_reference, stratified  # noqa: E402
from utility import measures  # noqa: E402

OUT = os.path.join('results', 'hardware')
STEP_PIPELINES = ['original', 'A', 'RM', 'B', 'C:ucry', 'C', 'C:cap', 'D', 'E', 'E:pca', 'A+C', 'A+D', 'A+B+C',
                  'A+B+C+RM', 'A+B+C+D']
FULL_PIPELINES = ['E', 'A+B+C+E+RM']
SECONDS_PER_JOB, SECONDS_PER_SHOT = 2.0, 3.5e-4       # công thức ước nhanh của IBM
KEYS = ['env', 'dataset', 'structure', 'pipeline', 'seed', 'n_records', 'M1', 'shots_base']


class Stop(Exception):
    """Dừng có kế hoạch (chạm trần phút QPU, job hỏng): phần đã đo vẫn được lưu."""


class Lost(Stop):
    """Mất kết nối khi chờ job. Job vẫn còn ở IBM, nên không gửi lại."""


# =============================================================================================
# Kho shot
# =============================================================================================
def circuit_key(job):
    """Mã của một mạch: hai job sinh ra cùng một mạch thì cùng mã. Cờ chồng chập đều (hướng B) chỉ tính khi
    nó thật sự đổi mạch (số trạng thái không phải lũy thừa của 2)."""
    L = job['layout']

    def uneven(flag, n, q):
        return bool(flag and 1 < n < 2 ** q)
    head = (L.structure, L.loader, L.D, L.K_loaded, L.M_loaded, L.n_i, L.n_c, L.n_m, uneven(L.esis_c, L.K_loaded, L.n_c),
            uneven(L.esis_m, L.M_loaded, L.n_m), uneven(L.esis_i, L.D, L.n_i))
    h = hashlib.sha1(repr(head).encode())
    for a in (job['records'], job['centroids']):
        h.update((np.round(np.asarray(a, dtype=float), 12) + 0.0).tobytes())
    return h.hexdigest()[:16]


class Store:
    """Mã mạch -> kết quả đo của từng shot, theo thứ tự đo. folder=None: chỉ giữ trong bộ nhớ."""

    def __init__(self, folder=None):
        self.dir, self.shots, self.info, self.jobs = folder, {}, {}, []
        if folder and os.path.exists(os.path.join(folder, 'jobs.json')):
            with open(os.path.join(folder, 'jobs.json'), encoding='utf-8') as f:
                saved = json.load(f)
            self.info, self.jobs = saved['circuits'], saved['jobs']
            if os.path.exists(os.path.join(folder, 'shots.npz')):
                with np.load(os.path.join(folder, 'shots.npz')) as z:
                    self.shots = {k: z[k] for k in z.files}

    def have(self, key):
        return len(self.shots.get(key, ()))

    def add(self, key, outcomes, at=None):
        """Nối shot mới vào cuối dãy; at: ghi từ vị trí này, để lấy lại một job hai lần không nhân đôi shot."""
        old, new = self.shots.get(key, np.zeros(0, np.uint32))[:at], np.asarray(outcomes, dtype=np.uint32)
        self.shots[key] = np.concatenate([old, new])

    def save(self, with_shots=True):
        """Ghi file tạm rồi đổi tên, nên tắt máy giữa chừng không làm hỏng dữ liệu đã có."""
        if not self.dir:
            return
        os.makedirs(self.dir, exist_ok=True)
        if with_shots:
            tmp = os.path.join(self.dir, 'shots_tmp.npz')
            np.savez_compressed(tmp, **self.shots)
            os.replace(tmp, os.path.join(self.dir, 'shots.npz'))
        tmp = os.path.join(self.dir, 'jobs_tmp.json')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({'jobs': self.jobs, 'circuits': self.info}, f, indent=1)
        os.replace(tmp, os.path.join(self.dir, 'jobs.json'))


# =============================================================================================
# Nơi chạy mạch
# =============================================================================================
class Device:
    """Nhận các mạch còn thiếu shot, gom thành job (một cấu trúc, một mức shot mỗi job) rồi chạy."""
    MAX_CIRCUITS = 500                                 # chia nhỏ job lớn: tải lên nhẹ, một job hỏng thì mất ít

    def __init__(self, store):
        self.store, self.sent = store, []              # sent: các job của lần chạy lệnh này

    def fill(self, requests):
        """requests: mã mạch -> {'job', 'builder', 'need' (tổng số shot phải có), 'rule' (luật của bài), 'tag'}."""
        groups = {}
        for key, r in requests.items():
            n = r['need'] - self.store.have(key)
            if n > 0:                                  # hai mức shot mỗi cấu trúc để số job ít; shot dư để dành cho D
                level = next((s for s in (r['rule'] // 4, r['rule']) if n <= s), n)
                groups.setdefault((r['tag'], level), []).append((key, r))
        n = self.MAX_CIRCUITS
        self.run([(tag, level, items[i:i + n]) for (tag, level), items in groups.items() for i in range(0, len(items), n)])

    def book(self, tag, level, items):
        rec = {'what': ' '.join(map(str, tag)), 'circuits': len(items), 'shots_per_circuit': int(level),
               'qpu_seconds_est': round(SECONDS_PER_JOB + SECONDS_PER_SHOT * level * len(items), 1),
               'keys': [k for k, _ in items], 'start': [self.store.have(k) for k, _ in items]}
        self.sent.append(rec)
        return rec

    def run(self, groups):
        raise NotImplementedError


class ExactDevice(Device):
    """Mạch lý tưởng: lấy mẫu từ phân bố đo chính xác (backend 'exact' của bộ mã)."""
    name = 'exact'

    def __init__(self, store):
        super().__init__(store)
        self.rng = {}

    def run(self, groups):
        for tag, level, items in groups:
            self.book(tag, level, items)
            for key, r in items:
                rng = self.rng.setdefault(key, np.random.default_rng(int(key, 16)))
                P = exact_probs(r['job']['layout'], r['job']['records'], r['job']['centroids'])
                self.store.add(key, rng.choice(len(P), size=level, p=P))
                self.store.info[key] = {'readout': [0.0] * r['job']['layout'].nbits, 'twoq': None, 'depth': None}


def _isa_info(isa, nbits, target):
    """Lỗi đọc đã hiệu chuẩn của qubit ứng với từng bit (hướng RM), số cổng 2 qubit và độ sâu sau biên dịch."""
    err = [0.0] * nbits
    for cb, q in _measure_map(isa).items():
        props = target['measure'].get((q,)) if 'measure' in target else None
        err[cb] = float(props.error) if props is not None and props.error is not None else 0.0
    return {'readout': err, 'twoq': _twoq(isa), 'depth': isa.depth()}


class FakeDevice(Device):
    """Biên dịch lên thiết bị IBM giả, chạy trên Aer với mô hình nhiễu hiệu chuẩn của thiết bị đó."""

    def __init__(self, store, name='FakeKingston'):
        super().__init__(store)
        self.name = name
        self.fake = FakeDeviceBackend(name)

    def run(self, groups):
        for tag, level, items in groups:
            t0 = time.time()
            self.book(tag, level, items)
            isa = self.fake.pm.run([r['builder'](r['job']) for _, r in items])
            res = self.fake.sim.run(isa, shots=level, memory=True, seed_simulator=int(items[0][0][:7], 16)
                                    + self.store.have(items[0][0])).result()
            for n, (key, r) in enumerate(items):
                self.store.add(key, [int(b, 2) for b in res.get_memory(n)])
                self.store.info[key] = _isa_info(isa[n], r['job']['layout'].nbits, self.fake.backend.target)
            self.store.save()
            print('[' + self.name + '] ' + ' '.join(map(str, tag)) + ': ' + str(len(items)) + ' mạch x ' + str(level)
                  + ' shot (' + str(round(time.time() - t0)) + ' giây)', flush=True)


class IBMDevice(Device):
    """Máy thật qua qiskit-ibm-runtime (Sampler, job mode). Mã job được ghi ngay khi gửi, nên có thể tắt máy
    rồi chạy lại đúng lệnh để lấy kết quả. local = tên thiết bị giả: chạy đúng đường mã này tại máy."""
    PENDING = 3                                        # gửi tối đa 3 job một lúc
    left = None                                        # số giây QPU còn lại của instance lúc bắt đầu (None: không biết)

    def __init__(self, store, name, instance=None, local=None, max_seconds=540.0, dynamical_decoupling=True):
        super().__init__(store)
        self.max_seconds, self.dd = float(max_seconds), dynamical_decoupling
        self.ibm = IBMBackend({'dry_run': False, 'backend_name': name, 'instance': instance, 'local_fake': local})
        self.name = local or self.ibm.backend.name
        self.service = None if local else self.ibm.backend.service

    def resume(self):
        """Lấy kết quả các job đã gửi ở lần chạy trước. Job hỏng thì bỏ qua: các mạch của nó được gửi lại sau đó."""
        for rec in [r for r in self.store.jobs if r['status'] == 'sent']:
            if self.service is None:
                rec['status'] = 'lost'
                continue
            print('[' + self.name + '] lấy lại job ' + rec['job_id'] + ' (' + rec['what'] + ')', flush=True)
            try:
                job = self.service.job(rec['job_id'])
            except Exception as exc:
                raise Lost('không hỏi được job ' + rec['job_id'] + ' (' + type(exc).__name__ + ': ' + str(exc)[:200]
                           + '). Kiểm tra mạng rồi chạy lại đúng lệnh này.')
            try:
                self.collect(job, rec)
            except Lost:
                raise
            except Stop as exc:
                print('[' + self.name + '] ' + str(exc), flush=True)

    def run(self, groups):
        problem = None                                 # một job bị chặn hay hỏng không kéo theo các job khác
        for i in range(0, len(groups), self.PENDING):
            waiting = []
            for g in groups[i:i + self.PENDING]:
                try:
                    waiting.append(self.submit(*g))
                except Stop as exc:
                    problem = exc
            for job, rec in waiting:
                try:
                    self.collect(job, rec)
                except Stop as exc:
                    problem = exc
        if problem is not None:
            raise problem

    def submit(self, tag, level, items):
        used = sum(r['qpu_seconds_est'] for r in self.sent)
        rec = self.book(tag, level, items)
        if self.left is not None and used + rec['qpu_seconds_est'] > self.left:      # hết phút thì job nằm chờ mãi
            self.sent.pop()
            raise Stop('instance chỉ còn ' + str(round(self.left)) + ' giây QPU lúc bắt đầu (đã gửi ~' + str(round(used))
                       + ' giây), không đủ cho job tiếp theo (' + rec['what'] + ', ~' + str(round(rec['qpu_seconds_est']))
                       + ' giây). Khi có thêm phút, chạy lại đúng lệnh này.')
        if used + rec['qpu_seconds_est'] > self.max_seconds:
            self.sent.pop()
            raise Stop('job tiếp theo (' + rec['what'] + ', ~' + str(round(rec['qpu_seconds_est'])) + ' giây) sẽ vượt trần '
                       + str(round(self.max_seconds)) + ' giây QPU của lần chạy này (đã gửi ~' + str(round(used)) + ' giây). '
                       'Chạy lại lệnh để đi tiếp, hoặc tăng --max-seconds.')
        isa = self.ibm.pm.run([r['builder'](r['job']) for _, r in items])
        for (key, r), c in zip(items, isa):
            self.store.info[key] = _isa_info(c, r['job']['layout'].nbits, self.ibm.backend.target)
        sampler = self.ibm._sampler_class()(mode=self.ibm.backend)
        sampler.options.dynamical_decoupling.enable = self.dd
        try:
            job = sampler.run(isa, shots=level)
        except Exception as exc:                       # ví dụ hết phút của gói: job chưa chạy, không tốn QPU
            self.sent.pop()
            raise Stop('IBM không nhận job ' + rec['what'] + ' (' + type(exc).__name__ + ': ' + str(exc)[:300] + ').')
        rec.update({'job_id': job.job_id(), 'status': 'sent', 'sent_at': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.store.jobs.append(rec)
        self.store.save(with_shots=False)
        print('[' + self.name + '] đã gửi job ' + rec['job_id'] + ': ' + rec['what'] + ', ' + str(rec['circuits'])
              + ' mạch x ' + str(level) + ' shot, ước ~' + str(round(rec['qpu_seconds_est'])) + ' giây QPU', flush=True)
        return job, rec

    def collect(self, job, rec):
        try:
            res = job.result()
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)[:300]
            try:
                state = job.status()
                state = str(getattr(state, 'name', state))
            except Exception:                          # không hỏi được trạng thái: mất mạng
                state = None
            if state not in ('ERROR', 'CANCELLED'):
                raise Lost('mất kết nối khi chờ job ' + rec['job_id'] + ' (' + error + '). Job vẫn còn ở IBM; chạy lại đúng '
                           'lệnh này để lấy kết quả.')
            rec['status'], rec['error'] = 'failed', error
            self.store.save(with_shots=False)
            raise Stop('job ' + rec['job_id'] + ' hỏng (' + error + '). Chạy lại đúng lệnh này thì chỉ job đó được gửi lại.')
        for n, key in enumerate(rec['keys']):
            bits = res[n].data.bit
            self.store.add(key, bits.to_bool_array(order='little') @ (1 << np.arange(bits.num_bits)), at=rec['start'][n])
        try:
            rec['qpu_seconds'] = job.usage()
        except Exception:                              # máy giả tại chỗ không có số này
            rec['qpu_seconds'] = None
        rec['status'] = 'done'
        self.store.save()
        print('[' + self.name + '] xong job ' + rec['job_id'] + ' (' + rec['what'] + '), QPU đã dùng: '
              + str(rec['qpu_seconds']) + ' giây', flush=True)


# =============================================================================================
# Chạy các pipeline theo nhịp chung
# =============================================================================================
class Reader(Backend):
    """Backend của một pipeline: xin đủ shot rồi đọc tiếp từ chỗ mình đã đọc trong kho."""

    def __init__(self, hub, tag, rule):
        super().__init__()
        self.hub, self.tag, self.rule, self.name = hub, tag, rule, 'shared'
        self.pos, self.jobs_seen, self.seen, self.errors = {}, {}, {}, deque()

    def run(self, jobs, builder, rng):
        store, plan, end = self.hub.device.store, [], dict(self.pos)
        for j in jobs:
            key = circuit_key(j)
            start = end.get(key, 0)
            end[key] = start + int(j['shots'])
            plan.append((key, j, start, end[key]))
        self.hub.wait(self, {key: {'job': j, 'builder': builder, 'need': end[key], 'rule': self.rule, 'tag': self.tag}
                             for key, j, _, _ in plan})
        self.pos, out = end, []
        self.errors = deque(store.info[key]['readout'] for key, _, _, _ in plan)
        for key, j, a, b in plan:
            cnt = np.bincount(store.shots[key][a:b], minlength=2 ** j['layout'].nbits).astype(float)
            self.jobs_seen[key], self.seen[key] = j, self.seen.get(key, 0) + cnt
            out.append(cnt)
        return out

    def readout_error(self, layout):                   # _run_jobs gọi đúng một lần cho mỗi job, theo thứ tự
        p = np.asarray(self.errors.popleft())
        return p, p


class Hub:
    """Mỗi pipeline chạy trong một luồng. Khi mọi pipeline còn chạy đều đang chờ shot, gom các mạch rồi chạy một lượt."""

    def __init__(self, device):
        self.device, self.cond, self.waiting, self.alive = device, threading.Condition(), {}, 0
        self.closed, self.refused, self.note = False, set(), None

    def wait(self, reader, requests):
        with self.cond:
            self.waiting[reader] = requests
            self.cond.notify_all()
            while reader in self.waiting and not self.closed:
                self.cond.wait(1.0)
            if self.closed or reader in self.refused:
                raise Stop('dừng')

    def run(self, tasks, on_done):
        """tasks: danh sách (reader, hàm). on_done(k, kết quả) được gọi khi một pipeline xong."""
        order, errors = [r for r, _ in tasks], []

        def body(k, fn):
            try:
                result = fn()
                with self.cond:
                    on_done(k, result)
            except Stop:
                pass
            except BaseException as exc:
                errors.append(exc)
            finally:
                with self.cond:
                    self.alive -= 1
                    self.cond.notify_all()
        self.alive = len(tasks)
        threads = [threading.Thread(target=body, args=(k, fn), daemon=True) for k, (_, fn) in enumerate(tasks)]
        for t in threads:
            t.start()
        try:
            while True:
                with self.cond:
                    while len(self.waiting) < self.alive:
                        self.cond.wait(0.5)
                    if self.alive == 0 or errors:
                        break
                    merged = {}
                    for r in (r for r in order if r in self.waiting):
                        for key, q in self.waiting[r].items():
                            if key not in merged or merged[key]['need'] < q['need']:
                                merged[key] = q
                try:
                    self.device.fill(merged)
                except Stop as exc:                    # pipeline đã đủ shot vẫn đi tiếp, pipeline thiếu shot thì dừng
                    self.note = str(exc)
                with self.cond:
                    self.refused |= {r for r, req in self.waiting.items()
                                     if any(self.device.store.have(k) < q['need'] for k, q in req.items())}
                    self.waiting.clear()
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.closed = True
                self.cond.notify_all()
            for t in threads:
                t.join(5)
        if errors:
            raise errors[0]


# =============================================================================================
# Một bước gán, trọn thuật toán
# =============================================================================================
def _conf(a, dataset, q, pipeline, seed):
    c = dict(config.PAPER_CONF)
    c.update({'dataset_name': dataset, 'quantization': q, 'pipeline': pipeline, 'seed': seed, 'M1': a.M1,
              'shots_base': a.shots_base, 'max_iterations': a.max_iterations, 'backend': 'exact'})
    return c


def make_step(a, hub, dataset, q, pipeline, seed):
    """Một bước gán của một pipeline trên tập con a.records bản ghi -> (reader, hàm trả về một hàng kết quả)."""
    ds = get_dataset(dataset)
    ref = get_reference(ds, config.PAPER_CONF['K'], seed)
    conf, Z, C0 = _conf(a, dataset, q, pipeline, seed), ds.original_df.values.astype(float), ref['C0']
    idx = stratified(ds.ground_truth, a.records, seed)
    truth = measures.sq_dists(Z[idx], C0).argmin(axis=1)
    method, rows, back = parse_pipeline(pipeline)['reduction'], idx, np.arange(len(idx))
    if method:                                         # E: giảm trên cả bộ, rồi chỉ chạy các từ mã của idx
        E = DEFAULT_CONF['E']
        W, C0, _, mapping, _ = reduce_data(Z, C0, method, pca_dim=E['pca_dim'][dataset], codebook_size=E['codebook_size'],
                                           seed=seed)
        ds = copy.copy(ds)
        ds.original_df = pd.DataFrame(W)
        rows, back = np.unique(mapping[idx], return_inverse=True)
        conf['pipeline'] = '+'.join(p for p in pipeline.split('+') if not p.startswith('E')) or 'original'
    qk = QKmeans(ds, conf)
    qk.prepare(C0, records=rows)
    qk.backend = reader = Reader(hub, (dataset, STRUCT[q], 'seed', seed), qk.shots)

    def run():
        lab_inf, _ = qk.assign_fixed(qk.X, qk.centroids, qk.records_norm, qk.centroids_norm, expected=True)
        st = qk.assignment()
        lab = np.asarray(qk.cluster_assignment)
        N0, N1 = st['N0'], st['N1']
        n, true_q = N0 + N1, measures.sq_dists(qk.X, qk.centroids) / 4.0
        got = n > 0
        info = [hub.device.store.info[k] for k in reader.pos]
        return {'accuracy': float((lab[back] == truth).mean()), 'ceiling': float((np.asarray(lab_inf)[back] == truth).mean()),
                'q_rmse': float(np.sqrt(np.mean((N1[got] / n[got] - true_q[got]) ** 2))),
                'tvd': float(np.mean([measures.tvd(exact_probs(j['layout'], j['records'], j['centroids']), reader.seen[k])
                                      for k, j in reader.jobs_seen.items()])),
                'shots': st['shots'], 'circuits': st['circuits'], 'rounds': st['rounds'],
                'useful_fraction': st['useful'] / max(st['shots'], 1),
                'twoq_max': max((i['twoq'] for i in info if i['twoq'] is not None), default=np.nan),
                'depth_max': max((i['depth'] for i in info if i['depth'] is not None), default=np.nan)}
    return reader, run


def make_full(a, hub, dataset, q, pipeline, seed):
    """Trọn thuật toán (như một hàng của results/main/runs.csv)."""
    ds = get_dataset(dataset)
    ref = get_reference(ds, config.PAPER_CONF['K'], seed)
    qk = QKmeans(ds, _conf(a, dataset, q, pipeline, seed))
    qk.prepare(ref['C0'])                              # để biết luật shot trên dữ liệu đã giảm
    qk.backend = reader = Reader(hub, (dataset, STRUCT[q], 'seed', seed), qk.shots)

    def run():
        qk.run(ref['C0'])
        s = qk.summary(ref)
        return {k: s[k] for k in ('sse', 'sse_ratio', 'ari_km', 'ari_truth', 'vmeasure_truth', 'silhouette', 'assign_acc_mean',
                                  'assign_acc_first', 'ceiling_first', 'iterations', 'shots_total', 'circuits_total',
                                  'useful_fraction') if k in s}
    return reader, run


def run_env(a, device):
    """Chạy mọi (bộ dữ liệu, cấu trúc, pipeline, hạt giống) trên một nơi chạy; ghi ngay từng hàng khi xong."""
    hub, make = Hub(device), make_full if a.full else make_step
    cases = [(ds, q, p, config.SEEDS[s]) for ds in a.datasets for s in range(a.seeds) for q in a.structures for p in a.pipelines]
    tasks = [make(a, hub, *c) for c in cases]
    rows = []

    def on_done(k, r):
        ds, q, p, seed = cases[k]
        n = get_dataset(ds).M if a.full else a.records
        rows.append({'env': device.name, 'dataset': ds, 'structure': STRUCT[q], 'pipeline': p, 'seed': seed, 'n_records': n,
                     'M1': a.M1 if q == 3 else 0, 'shots_base': a.shots_base, **r, 'time': time.strftime('%Y-%m-%d %H:%M')})
        if a.out:
            save_rows(a, rows)
    try:
        hub.run(tasks, on_done)
        note = hub.note
    except KeyboardInterrupt:
        note = 'bị ngắt. Job đã gửi vẫn chạy trên máy IBM; chạy lại đúng lệnh này để lấy kết quả.'
    print('[' + device.name + '] xong ' + str(len(rows)) + '/' + str(len(cases)) + ' cấu hình'
          + ('' if note is None else '. Dừng: ' + note), flush=True)
    return pd.DataFrame(rows), note


def save_rows(a, rows):
    """Thêm hàng vào step.csv / full.csv; hàng cùng khoá được thay bằng kết quả mới."""
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'full.csv' if a.full else 'step.csv')
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        drop = set(map(tuple, new[KEYS].astype(str).values))
        old = old[[tuple(r) not in drop for r in old[KEYS].astype(str).values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# =============================================================================================
# Lệnh
# =============================================================================================
def cmd_plan(a):
    a.out = None
    device = ExactDevice(Store())
    df, _ = run_env(a, device)
    t = pd.DataFrame(device.sent)
    t['structure'] = [w.split(' ')[1] for w in t.what]
    g = t.groupby('structure', sort=False).agg(job=('circuits', 'size'), mach=('circuits', 'sum'),
                                               giay_QPU=('qpu_seconds_est', 'sum'))
    g['shot'] = (t.circuits * t.shots_per_circuit).groupby(t.structure).sum()
    print('\nGộp mạch dùng chung (cách hardware.py gửi):')
    print(g[['job', 'mach', 'shot', 'giay_QPU']].to_string())
    total = t.qpu_seconds_est.sum()
    alone = df.shots.sum() * SECONDS_PER_SHOT + df.rounds.sum() * SECONDS_PER_JOB if not a.full else np.nan
    print('Tổng: ' + str(len(t)) + ' job, ' + str(int(t.circuits.sum())) + ' mạch, ~' + str(round(total)) + ' giây QPU ≈ '
          + str(round(total / 60, 1)) + ' phút' + ('' if a.full else '; nếu gửi riêng từng pipeline: ~' + str(round(alone / 60, 1))
                                                   + ' phút') + '.')
    print('Ước tính theo công thức nhanh của IBM: 2 giây mỗi job + 0,35 ms mỗi shot. Hướng D trên máy có nhiễu thường cần '
          'thêm vài job. Trần mỗi lần chạy lệnh real: --max-seconds ' + str(round(a.max_seconds)) + '.')
    return t


def cmd_sim(a):
    run_env(a, ExactDevice(Store()))
    folder = os.path.join(a.out, a.fake + ('_full' if a.full else ''))
    run_env(a, FakeDevice(Store(folder), a.fake))
    cmd_compare(a)


def cmd_real(a):
    if a.local:
        a.out = os.path.join('results', 'hardware_thu')
    try:
        device = IBMDevice(None, a.device, a.instance, a.local, a.max_seconds, not a.no_dd)
    except Exception as exc:
        sys.exit('Không kết nối được máy ' + str(a.device) + ' (' + type(exc).__name__ + ': ' + str(exc)[:300] + ').\n'
                 'Chạy: python hardware.py check')
    device.store = Store(os.path.join(a.out, device.name + ('_full' if a.full else '')))
    if not a.local:
        device.left = show_quota(device.service)
    try:
        device.resume()
    except Stop as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit('Bị ngắt khi đang chờ job cũ; chạy lại đúng lệnh này để chờ tiếp.')
    _, note = run_env(a, device)
    used = [r.get('qpu_seconds') for r in device.store.jobs if r['status'] == 'done']
    print('QPU đã dùng cho thư mục này: ' + str(round(sum(u for u in used if u), 1)) + ' giây (' + str(len(used)) + ' job).')
    cmd_compare(a)
    if note:
        sys.exit(1)


def show_quota(service):
    """In mức dùng của instance; trả về số giây QPU còn lại, None nếu không biết. 1 RU = 1 phút QPU."""
    try:
        u = service.usage()
    except Exception as exc:
        print('Không đọc được số phút còn lại (' + type(exc).__name__ + '); xem ở trang quantum.cloud.ibm.com.')
        return None
    print('Mức dùng của instance: ' + ', '.join(k + ' = ' + str(u[k]) for k in sorted(u) if k.startswith('usage_')))
    left = [u[k] * s for k, s in (('usage_remaining_seconds', 1.0), ('usage_remaining_ru', 60.0)) if u.get(k) is not None]
    if left:
        print('Còn ~' + str(round(min(left))) + ' giây QPU (' + str(round(min(left) / 60, 1)) + ' phút).')
    return min(left) if left else None


def cmd_check(a):
    from qiskit_ibm_runtime import QiskitRuntimeService, __version__
    print('qiskit-ibm-runtime ' + __version__)
    try:
        service = QiskitRuntimeService(**({'instance': a.instance} if a.instance else {}))
    except Exception as exc:
        sys.exit('Chưa đăng nhập được (' + type(exc).__name__ + ': ' + str(exc)[:300] + ').')
    show_quota(service)
    for b in service.backends(operational=True, simulator=False):
        print(b.name.ljust(18) + str(b.num_qubits).rjust(4) + ' qubit, ' + str(b.status().pending_jobs) + ' job đang chờ')


def cmd_compare(a):
    from utility.hardware_report import render
    path = render(a.out)
    print('bảng và biểu đồ: ' + path if path else 'chưa có kết quả nào trong ' + a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Mọi pipeline trên máy IBM thật và trên giả lập, cùng các mạch')
    ap.add_argument('cmd', choices=['check', 'plan', 'sim', 'real', 'compare'])
    ap.add_argument('--device', default='ibm_kingston', help='tên máy IBM (xem: python hardware.py check)')
    ap.add_argument('--instance', default=None, help='CRN hoặc tên instance nếu tài khoản có nhiều instance')
    ap.add_argument('--local', default=None, help='chạy thử đường gửi job trên thiết bị giả, ví dụ FakeKingston')
    ap.add_argument('--fake', default='FakeKingston', help='thiết bị giả của lệnh sim')
    ap.add_argument('--datasets', default='iris', help='iris | wine | iris,wine')
    ap.add_argument('--structures', default='1,2,3', help='1 = q1:1, 2 = q1:k, 3 = qM:k')
    ap.add_argument('--pipelines', default=None, help="cách nhau bằng dấu phẩy, ví dụ 'original,A+B+C'; all = cả 15 pipeline")
    ap.add_argument('--records', type=int, default=12, help='số bản ghi của một bước gán')
    ap.add_argument('--seeds', type=int, default=1, help='số hạt giống (mỗi hạt giống: tâm đầu và tập bản ghi khác)')
    ap.add_argument('--M1', type=int, default=2, help='qM:k: số bản ghi mỗi mạch')
    ap.add_argument('--shots-base', type=int, default=1024)
    ap.add_argument('--full', action='store_true', help='chạy trọn thuật toán thay vì một bước gán')
    ap.add_argument('--max-iterations', type=int, default=config.PAPER_CONF['max_iterations'])
    ap.add_argument('--max-seconds', type=float, default=540, help='trần giây QPU ước tính của một lần chạy lệnh real')
    ap.add_argument('--no-dd', action='store_true', help='tắt dynamical decoupling')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args(argv)
    a.datasets = a.datasets.split(',')
    a.structures = [int(q) for q in a.structures.split(',')]
    if a.pipelines == 'all':
        a.pipelines = STEP_PIPELINES
    else:
        a.pipelines = a.pipelines.split(',') if a.pipelines else (FULL_PIPELINES if a.full else STEP_PIPELINES)
    for p in a.pipelines:
        parse_pipeline(p)                              # báo lỗi sớm nếu gõ sai tên
    return {'check': cmd_check, 'plan': cmd_plan, 'sim': cmd_sim, 'real': cmd_real, 'compare': cmd_compare}[a.cmd](a)


if __name__ == '__main__':
    main()
