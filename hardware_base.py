"""Phần dùng chung của hardware.py và hardware_qi.py: mã mạch, kho shot, khuôn của một nơi chạy mạch."""
import hashlib
import json
import os

import numpy as np

from backend import _measure_map, _twoq, exact_probs

SECONDS_PER_JOB, SECONDS_PER_SHOT = 2.0, 3.5e-4       # công thức ước nhanh của IBM


class Stop(Exception):
    """Dừng có kế hoạch (chạm trần phút QPU, job hỏng): phần đã đo vẫn được lưu."""


class Lost(Stop):
    """Mất kết nối khi chờ job. Job vẫn còn trên máy chủ, nên không gửi lại."""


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
        self.dir, self.shots, self.info, self.jobs, self.calibration = folder, {}, {}, [], []
        if folder and os.path.exists(os.path.join(folder, 'jobs.json')):
            with open(os.path.join(folder, 'jobs.json'), encoding='utf-8') as f:
                saved = json.load(f)
            self.info, self.jobs, self.calibration = saved['circuits'], saved['jobs'], saved.get('calibration', [])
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
            json.dump({'jobs': self.jobs, 'circuits': self.info, 'calibration': self.calibration}, f, indent=1)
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

    def seconds(self, level, circuits):
        return SECONDS_PER_JOB + SECONDS_PER_SHOT * level * circuits

    def book(self, tag, level, items):
        rec = {'what': ' '.join(map(str, tag)), 'circuits': len(items), 'shots_per_circuit': int(level),
               'qpu_seconds_est': round(self.seconds(level, len(items)), 1),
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
