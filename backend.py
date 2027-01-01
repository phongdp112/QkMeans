"""Nơi chạy mạch (conf['backend']).

    'exact'      phân bố đo chính xác của mạch lý tưởng tính bằng công thức đóng, rồi lấy mẫu đa thức
                 (tương đương máy mô phỏng lý tưởng, đã kiểm bằng Statevector trong tests/; nhanh nên
                 dùng cho lưới nhiều hạt giống)
    'aer'        mạch Qiskit thật trên AerSimulator lý tưởng
    'aer_noise'  mạch Qiskit thật trên AerSimulator có nhiễu khử cực (p1, p2) và lỗi đọc
    'fake'       mạch biên dịch lên thiết bị IBM giả (sơ đồ nối và nhiễu hiệu chuẩn thật), chạy trên Aer
    'ibm'        máy IBM thật qua qiskit-ibm-runtime (cần tài khoản); dry_run=True chỉ biên dịch và
                 ước tính thời gian QPU

Mọi backend trả về, cho mỗi mạch, một vecto số đếm theo số nguyên o đọc từ các bit đo
(bit 0 = r nếu có, rồi a, rồi c, rồi qramindex), và ước lượng lỗi đọc từng bit cho hướng RM.

Một "job" là dict {'layout', 'records', 'centroids', 'shots'}; backend dựng mạch bằng hàm 'builder'
do QKmeans truyền vào (QKmeans.make_circuit), nên mạch chạy trên máy thật chính là mạch trong QKmeans.py.
"""
import time

import numpy as np

from QRAM import cell_vectors


# =============================================================================================
# Phân bố chính xác (backend 'exact')
# =============================================================================================
def exact_probs(layout, records, centroids):
    """Xác suất của từng số nguyên đo o. Với ô (bản ghi v, tâm t) có trọng số chồng chập w(v) w(t):
        amplitude / cap :  P(a=0, v, t) = w |mu_t + x_v|^2 / 4,      P(a=1, v, t) = w |mu_t - x_v|^2 / 4
        ffqram / ucry   :  P(a=0, r=1, v, t) = w |mu_t + x_v|^2 / (4S), P(a=1, r=1, v, t) = w |mu_t - x_v|^2 / (4S)
                           P(a, r=0, v, t) = w sum_s (sqrt(1-mu_s^2) +- sqrt(1-x_s^2))^2 / (4S)
    với S là số chỉ số đặc trưng trong chồng chập."""
    R, C = cell_vectors(layout, records, centroids)
    W = layout.w_m()[:, None] * layout.w_c()[None, :]                        # (V, T)
    if layout.has_r:
        S = layout.feature_slots
        Rs, Cs = R[:, :S], C[:, :S]
        plus = ((Cs[None, :, :] + Rs[:, None, :]) ** 2).sum(-1)
        minus = ((Cs[None, :, :] - Rs[:, None, :]) ** 2).sum(-1)
        A = np.sqrt(np.clip(1.0 - Cs ** 2, 0.0, 1.0))
        B = np.sqrt(np.clip(1.0 - Rs ** 2, 0.0, 1.0))
        p0 = ((A[None, :, :] + B[:, None, :]) ** 2).sum(-1)
        p1 = ((A[None, :, :] - B[:, None, :]) ** 2).sum(-1)
        f = W / (4.0 * S)
        P = np.empty(W.shape + (2, 2))                                       # (v, t, a, r)
        P[..., 0, 1], P[..., 1, 1] = f * plus, f * minus
        P[..., 0, 0], P[..., 1, 0] = f * p0, f * p1
    else:
        plus = ((C[None, :, :] + R[:, None, :]) ** 2).sum(-1)
        minus = ((C[None, :, :] - R[:, None, :]) ** 2).sum(-1)
        P = np.empty(W.shape + (2,))                                         # (v, t, a)
        P[..., 0], P[..., 1] = W * plus / 4.0, W * minus / 4.0
    P = P.reshape(-1)
    return P / P.sum()


def cell_counts(counts, layout):
    """Số đếm n0 (a = 0) và n1 (a = 1) của từng ô (bản ghi v, tâm t), chỉ lấy r = 1 nếu có r."""
    arr = np.asarray(counts, dtype=float)
    if layout.has_r:
        arr = arr.reshape(2 ** layout.n_m, 2 ** layout.n_c, 2, 2)           # (v, t, a, r)
        return arr[:, :, 0, 1], arr[:, :, 1, 1]
    arr = arr.reshape(2 ** layout.n_m, 2 ** layout.n_c, 2)                   # (v, t, a)
    return arr[:, :, 0], arr[:, :, 1]


def _per_bit(p, nbits):
    return np.broadcast_to(np.asarray(p, dtype=float), (nbits,))


def apply_readout(P, nbits, p01, p10):
    """Lỗi đọc độc lập trên từng bit: p01 = P(đọc 1 | 0), p10 = P(đọc 0 | 1)."""
    p01, p10 = _per_bit(p01, nbits), _per_bit(p10, nbits)
    if not (p01.any() or p10.any()):
        return P
    T = P.reshape((2,) * nbits)
    for bit in range(nbits):
        A = np.array([[1 - p01[bit], p10[bit]], [p01[bit], 1 - p10[bit]]])  # A[đọc, thật]
        axis = nbits - 1 - bit
        T = np.moveaxis(np.tensordot(A, T, axes=([1], [axis])), 0, axis)
    return T.reshape(-1)


def mitigate_readout(counts, nbits, p01, p10):
    """Hướng RM: nghịch đảo ma trận nhầm lẫn của từng bit (dạng tích tensor); số đếm âm bị cắt về 0
    và tổng số đếm được giữ nguyên."""
    p01, p10 = _per_bit(p01, nbits), _per_bit(p10, nbits)
    if not (p01.any() or p10.any()):
        return np.asarray(counts, dtype=float)
    T = np.asarray(counts, dtype=float).reshape((2,) * nbits)
    for bit in range(nbits):
        Ainv = np.linalg.inv(np.array([[1 - p01[bit], p10[bit]], [p01[bit], 1 - p10[bit]]]))
        axis = nbits - 1 - bit
        T = np.moveaxis(np.tensordot(Ainv, T, axes=([1], [axis])), 0, axis)
    out = np.clip(T.reshape(-1), 0.0, None)
    tot = float(np.sum(counts))
    return out * (tot / out.sum()) if out.sum() > 0 else out


def counts_to_vector(counts, nbits):
    """Đổi dict số đếm của Qiskit ('0110': 37, ...) thành vecto theo số nguyên o."""
    vec = np.zeros(2 ** nbits)
    for key, n in counts.items():
        vec[int(key.replace(' ', ''), 2)] += n
    return vec


# =============================================================================================
# Các backend
# =============================================================================================
class Backend:
    name = 'base'

    def __init__(self):
        self.log = {'circuits': 0, 'shots': 0, 'seconds': 0.0, 'jobs': []}

    def run(self, jobs, builder, rng):
        raise NotImplementedError

    def readout_error(self, layout):
        """(p01, p10) theo từng bit đo, dùng cho hướng RM."""
        return 0.0, 0.0

    def _account(self, jobs, t0):
        self.log['circuits'] += len(jobs)
        self.log['shots'] += int(sum(j['shots'] for j in jobs))
        self.log['seconds'] += time.time() - t0


class ExactBackend(Backend):
    name = 'exact'

    def __init__(self, readout_error=0.0):
        super().__init__()
        self.p = float(readout_error)

    def probs(self, job):
        P = exact_probs(job['layout'], job['records'], job['centroids'])
        return apply_readout(P, job['layout'].nbits, self.p, self.p) if self.p else P

    def run(self, jobs, builder, rng):
        t0 = time.time()
        out = [rng.multinomial(int(j['shots']), self.probs(j)) for j in jobs]
        self._account(jobs, t0)
        return out

    def expected(self, jobs):
        """Số đếm ở số shot vô hạn (shots x xác suất): dùng để đo 'trần' của một luật quyết định."""
        return [j['shots'] * self.probs(j) for j in jobs]

    def readout_error(self, layout):
        return self.p, self.p


def _group_by_shots(jobs):
    groups = {}
    for k, j in enumerate(jobs):
        groups.setdefault(int(j['shots']), []).append(k)
    return groups


def _measure_map(isa_circ):
    """bit cổ điển -> qubit vật lý của các phép đo trong mạch đã biên dịch."""
    out = {}
    for ins in isa_circ.data:
        if ins.operation.name == 'measure':
            out[isa_circ.find_bit(ins.clbits[0]).index] = isa_circ.find_bit(ins.qubits[0]).index
    return out


def _twoq(circ):
    return int(sum(v for g, v in circ.count_ops().items() if g in ('cz', 'ecr', 'cx')))


class AerBackend(Backend):
    """Mạch Qiskit thật trên AerSimulator: lý tưởng (noise=None) hoặc có nhiễu khử cực + lỗi đọc."""
    name = 'aer'

    def __init__(self, noise=None, optimization_level=1):
        super().__init__()
        from qiskit_aer import AerSimulator

        self.noise = noise if noise and any(noise.get(k, 0) for k in ('p1', 'p2', 'readout')) else None
        self.opt = optimization_level
        if self.noise:
            self.name = 'aer_noise'
            self.basis = ['rz', 'sx', 'x', 'cx']
            self.sim = AerSimulator(noise_model=self._noise_model(**self.noise))
        else:
            self.basis = None
            self.sim = AerSimulator()

    def _noise_model(self, p1=0.0, p2=0.0, readout=0.0):
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

        nm = NoiseModel(basis_gates=['rz', 'sx', 'x', 'cx'])
        if p1:
            nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['sx', 'x'])
        if p2:
            nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
        if readout:
            nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
        return nm

    def transpile(self, circuits):
        from qiskit import transpile

        if self.basis:
            return transpile(circuits, basis_gates=self.basis, optimization_level=self.opt)
        return transpile(circuits, self.sim, optimization_level=0)

    def run(self, jobs, builder, rng):
        t0 = time.time()
        circs = self.transpile([builder(j) for j in jobs])
        out = [None] * len(jobs)
        for shots, idx in _group_by_shots(jobs).items():
            res = self.sim.run([circs[k] for k in idx], shots=shots,
                               seed_simulator=int(rng.integers(2 ** 31))).result()
            for n, k in enumerate(idx):
                out[k] = counts_to_vector(res.get_counts(n), jobs[k]['layout'].nbits)
        self._account(jobs, t0)
        return out

    def readout_error(self, layout):
        p = float(self.noise.get('readout', 0.0)) if self.noise else 0.0
        return p, p


class FakeDeviceBackend(Backend):
    """Mạch biên dịch lên một thiết bị IBM giả (FakeKingston, FakeFez, FakeMarrakesh, ...) rồi chạy trên Aer
    với mô hình nhiễu hiệu chuẩn của thiết bị đó."""
    name = 'fake'

    def __init__(self, device='FakeKingston', optimization_level=3):
        super().__init__()
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime import fake_provider

        self.backend = getattr(fake_provider, device)()
        self.sim = AerSimulator.from_backend(self.backend)
        self.pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=self.backend,
                                               seed_transpiler=0)
        self.name = 'fake:' + device
        self._last_ro = {}

    def _readout_per_bit(self, isa, nbits):
        target = self.backend.target
        errs = np.zeros(nbits)
        for cb, q in _measure_map(isa).items():
            props = target['measure'].get((q,)) if 'measure' in target else None
            errs[cb] = props.error if props is not None and props.error is not None else 0.0
        return errs

    def run(self, jobs, builder, rng):
        t0 = time.time()
        isa = self.pm.run([builder(j) for j in jobs])
        out = [None] * len(jobs)
        for k, circ in enumerate(isa):
            self._last_ro[jobs[k]['layout']] = self._readout_per_bit(circ, jobs[k]['layout'].nbits)
        for shots, idx in _group_by_shots(jobs).items():
            res = self.sim.run([isa[k] for k in idx], shots=shots,
                               seed_simulator=int(rng.integers(2 ** 31))).result()
            for n, k in enumerate(idx):
                out[k] = counts_to_vector(res.get_counts(n), jobs[k]['layout'].nbits)
        self._account(jobs, t0)
        return out

    def readout_error(self, layout):
        p = self._last_ro.get(layout, 0.0)
        return p, p


class DryRun(Exception):
    """IBMBackend(dry_run=True) dừng ở đây sau khi biên dịch, kèm ước tính thời gian QPU."""


class IBMBackend(Backend):
    """Máy IBM thật qua qiskit-ibm-runtime. Khoá cấu hình (conf['ibm']): channel, token (hoặc tài khoản đã
    lưu), instance, backend_name (bỏ trống = máy ít bận nhất), dynamical_decoupling, twirling, dry_run,
    local_fake (chạy đúng đường mã Sampler trên thiết bị giả), dry_run_device, seconds_per_shot,
    seconds_per_job (công thức ước tính thời gian QPU của IBM)."""
    name = 'ibm'

    def __init__(self, ibm_conf=None, optimization_level=3):
        super().__init__()
        from qiskit.transpiler import generate_preset_pass_manager

        self.cfg = dict(ibm_conf or {})
        self.dry_run = bool(self.cfg.get('dry_run', True))
        local = self.cfg.get('local_fake')
        if local:
            from qiskit_ibm_runtime import fake_provider
            self.backend = getattr(fake_provider, local)()
            self.name = 'ibm-local:' + local
        else:
            from qiskit_ibm_runtime import QiskitRuntimeService
            kw = {k: self.cfg[k] for k in ('channel', 'token', 'instance') if self.cfg.get(k)}
            try:
                service = QiskitRuntimeService(**kw)
                name = self.cfg.get('backend_name')
                self.backend = service.backend(name) if name else service.least_busy(operational=True, simulator=False)
                self.name = 'ibm:' + self.backend.name
            except Exception as exc:  # chưa lưu tài khoản / không có mạng
                if not self.dry_run:
                    raise
                from qiskit_ibm_runtime import fake_provider
                dev = self.cfg.get('dry_run_device', 'FakeKingston')
                print('[ibm] chưa có tài khoản IBM (' + type(exc).__name__ + '); dry run ước tính trên ' + dev)
                self.backend = getattr(fake_provider, dev)()
                self.name = 'ibm-dry-run:' + dev
        self.pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=self.backend,
                                               seed_transpiler=0)
        self.estimates = []
        self._last_ro = {}

    def estimate_seconds(self, shots):
        """Công thức ước nhanh của IBM: khoảng 2 giây mỗi job cộng khoảng 0,35 ms mỗi shot."""
        per_shot = float(self.cfg.get('seconds_per_shot', 3.5e-4))
        per_job = float(self.cfg.get('seconds_per_job', 2.0))
        return per_job + per_shot * float(np.sum(shots))

    def _sampler_class(self):
        """Từ qiskit-ibm-runtime 0.50, IBM khuyên dùng executor_sampler.Sampler (SamplerV2 bị đánh dấu lỗi thời)."""
        try:
            from qiskit_ibm_runtime.executor_sampler import Sampler
            return Sampler
        except ImportError:
            from qiskit_ibm_runtime import SamplerV2
            return SamplerV2

    def run(self, jobs, builder, rng):
        t0 = time.time()
        isa = self.pm.run([builder(j) for j in jobs])
        shots = [int(j['shots']) for j in jobs]
        self.estimates.append({'circuits': len(isa), 'shots': int(sum(shots)),
                               'qpu_seconds_est': self.estimate_seconds(shots),
                               'max_twoq': max(_twoq(c) for c in isa), 'max_depth': max(c.depth() for c in isa)})
        target = self.backend.target
        for k, c in enumerate(isa):
            errs = np.zeros(jobs[k]['layout'].nbits)
            for cb, q in _measure_map(c).items():
                props = target['measure'].get((q,)) if 'measure' in target else None
                errs[cb] = props.error if props is not None and props.error is not None else 0.0
            self._last_ro[jobs[k]['layout']] = errs
        if self.dry_run:
            raise DryRun(self.estimates[-1])
        sampler = self._sampler_class()(mode=self.backend)
        try:
            if self.cfg.get('dynamical_decoupling', True):
                sampler.options.dynamical_decoupling.enable = True
            if self.cfg.get('twirling', False):
                sampler.options.twirling.enable_gates = True
                sampler.options.twirling.enable_measure = True
        except AttributeError:
            print('[ibm] phiên bản Sampler này không có tuỳ chọn dynamical_decoupling/twirling; chạy không dùng')
        out = [None] * len(jobs)
        for s, idx in _group_by_shots(jobs).items():      # từ runtime 0.52, một job chỉ nhận một mức shot
            job = sampler.run([isa[k] for k in idx], shots=s)
            res = job.result()
            for n, k in enumerate(idx):
                out[k] = counts_to_vector(res[n].data.bit.get_counts(), jobs[k]['layout'].nbits)
            self.log['jobs'].append({'job_id': getattr(job, 'job_id', lambda: 'local')(),
                                     'usage_seconds': _usage(job)})
        self._account(jobs, t0)
        return out

    def readout_error(self, layout):
        p = self._last_ro.get(layout, 0.0)
        return p, p


def make_backend(conf):
    """Tạo backend theo conf['backend'] ('exact' | 'aer' | 'aer_noise' | 'fake' | 'ibm')."""
    kind = conf.get('backend', 'exact')
    if kind == 'exact':
        return ExactBackend(readout_error=conf.get('noise', {}).get('readout', 0.0))
    if kind == 'aer':
        return AerBackend(None, optimization_level=conf.get('optimization_level', 1))
    if kind == 'aer_noise':
        return AerBackend(conf.get('noise', {}), optimization_level=conf.get('optimization_level', 1))
    if kind == 'fake':
        return FakeDeviceBackend(conf.get('device', 'FakeKingston'), conf.get('optimization_level', 3))
    if kind == 'ibm':
        return IBMBackend(conf.get('ibm', {}), conf.get('optimization_level', 3))
    raise ValueError("backend không hợp lệ: " + str(kind))


def _usage(job):
    """Số giây QPU đã tính cho một job; None nếu nơi chạy không báo (thiết bị giả tại máy)."""
    try:
        return job.usage()
    except Exception:
        return None
