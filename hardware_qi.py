"""Quantum Inspire: máy thật Tuna-17 (17 qubit siêu dẫn của QuTech, Hà Lan), dùng miễn phí.

Đường đi của một mạch:
    mạch Qiskit -> đặt lên sơ đồ chip (cổng u, cz) -> chỉ còn rz, ry, cz, góc là bội của 5 độ -> gửi theo lượt, mỗi
    lượt tối đa 5 mạch -> chuỗi bit của từng shot -> kho shot dùng chung (hardware_base.Store)

Vì sao chỉ dùng rz, ry, cz: cz là cổng hai qubit gốc của chip, máy làm tròn mọi góc quay tới bội của pi/36, và cổng
rx của Tuna-17 từng bị báo là quay ngược dấu. Với ba cổng này, đảo dấu mọi ry, hoặc mọi rz, không làm đổi xác suất
đo, nên kết quả không phụ thuộc quy ước dấu của máy.

Trước khi gửi mạch, chương trình đo lỗi đọc của từng qubit và lỗi cz của từng cặp (8 mạch, 2 lượt), rồi đặt các mạch
vào vùng chip tốt nhất lúc đó. Lỗi đọc này cũng là số mà hướng RM dùng để sửa số đếm.
"""
import asyncio
import logging
import os
import sys
import time
import warnings
from collections import Counter, deque

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import CZGate, UGate
from qiskit.transpiler import InstructionProperties, Target, generate_preset_pass_manager

from backend import _twoq, mitigate_readout
from hardware_base import Device, Lost, Stop

STEP = np.pi / 36                                      # góc quay của chip Tuna là bội của 5 độ
TUNA17 = [(0, 1), (0, 2), (1, 4), (2, 4), (2, 5), (3, 5), (3, 6), (4, 7), (4, 8), (5, 8), (5, 9), (6, 9), (7, 10), (7, 11),
          (8, 11), (8, 12), (9, 12), (10, 13), (11, 13), (11, 14), (12, 14), (12, 15), (14, 16), (15, 16)]
SECONDS_PER_CIRCUIT, SECONDS_PER_SHOT = 2.6, 5.3e-4    # thời gian chạy đo được trên Tuna-17
SECONDS_PER_BATCH = (30, 90)                           # mỗi lượt kể cả biên dịch, nạp xung (FAQ của Quantum Inspire)
CAL_SHOTS, CAL_DEPTH = 4096, 12                        # hiệu chuẩn: số shot mỗi mạch, số cz liên tiếp trên mỗi cặp
LOGIN = 'Chạy lệnh: python hardware.py login'


# =============================================================================================
# Chip: sơ đồ nối, sai số, biên dịch
# =============================================================================================
class Chip:
    """Sơ đồ nối qubit, lỗi đọc từng qubit (p01: 0 đọc thành 1, p10: 1 đọc thành 0), lỗi cz từng cặp.
    Trình biên dịch dùng các sai số này để chọn chỗ đặt mạch."""

    def __init__(self, n, pairs, step=STEP, p01=0.02, p10=0.05, cz=0.01, ry=1e-3):
        self.n, self.step, self.ry = int(n), step, ry
        self.pairs = sorted({tuple(sorted(map(int, p))) for p in pairs})
        self.p01, self.p10 = np.broadcast_to(p01, n).astype(float), np.broadcast_to(p10, n).astype(float)
        self.cz = {p: float(cz[p] if isinstance(cz, dict) else cz) for p in self.pairs}
        t = Target(num_qubits=self.n)
        t.add_instruction(UGate(*map(Parameter, 'abc')), {(q,): InstructionProperties(error=ry) for q in range(self.n)})
        t.add_instruction(CZGate(), {e: InstructionProperties(error=self.cz[p]) for p in self.pairs for e in (p, p[::-1])})
        t.add_instruction(Measure(), {(q,): InstructionProperties(error=(self.p01[q] + self.p10[q]) / 2) for q in range(self.n)})
        self.pm = generate_preset_pass_manager(optimization_level=3, target=t, seed_transpiler=0)

    def compile(self, circuits):
        """-> danh sách (mạch chỉ có rz, ry, cz, đo; danh sách qubit vật lý của từng bit đo)."""
        return [self.native(c) for c in self.pm.run(circuits)]

    def native(self, isa):
        """Cổng u thành rz, ry. rz đi xuyên cz nên được dồn về sau; rz đứng ngay sau |0> hoặc ngay trước phép đo không đổi
        xác suất nên bỏ. Qubit q luôn được đo vào bit q, nên đọc chuỗi kết quả theo bit hay theo qubit đều như nhau."""
        def snap(a):
            a = round(a / self.step) * self.step if self.step else a
            a = (a + np.pi) % (2 * np.pi) - np.pi
            return 0.0 if abs(a) < 1e-9 else a
        out = QuantumCircuit(QuantumRegister(self.n, 'q'), ClassicalRegister(self.n, 'b'), name=isa.name)
        z, ground, where = [0.0] * self.n, [True] * self.n, {}
        for ins in isa.data:
            name, q = ins.operation.name, [isa.find_bit(b).index for b in ins.qubits]
            if name == 'u':
                theta, phi, lam = map(float, ins.operation.params)
                q = q[0]
                if snap(theta) == 0.0:
                    z[q] += phi + lam
                    continue
                if not ground[q] and snap(z[q] + lam) != 0.0:
                    out.rz(snap(z[q] + lam), q)
                out.ry(snap(theta), q)
                z[q], ground[q] = phi, False
            elif name == 'cz':
                if not (ground[q[0]] or ground[q[1]]):      # cz với một qubit còn ở |0> không làm gì
                    out.cz(*q)
            elif name == 'measure':
                where[isa.find_bit(ins.clbits[0]).index] = q[0]
            elif name != 'barrier':
                raise ValueError('cổng ' + name + ' chưa được hỗ trợ trên Quantum Inspire')
        out.barrier()
        for q in where.values():
            out.measure(q, q)
        return out, [where[b] for b in range(len(where))]

    def info(self, circuit, where):
        """Số liệu của một mạch đã biên dịch, cùng khuôn với hardware_base._isa_info."""
        p01, p10 = self.p01[where].tolist(), self.p10[where].tolist()
        return {'readout': [(a + b) / 2 for a, b in zip(p01, p10)], 'p01': p01, 'p10': p10, 'twoq': _twoq(circuit),
                'depth': circuit.depth(), 'qubits': list(map(int, where))}


def integers(strings):
    """Chuỗi bit của từng shot (ký tự ngoài cùng bên phải là qubit 0) -> số nguyên, bit q là qubit q."""
    return np.array([int(s, 2) for s in strings], dtype=np.int64)


def outcomes(strings, where):
    """Kết quả từng shot của cả chip (chuỗi bit, hoặc số nguyên) -> số nguyên đo o của mạch gốc."""
    v = strings if isinstance(strings, np.ndarray) else integers(strings)
    return sum(((v >> q) & 1) << b for b, q in enumerate(where)).astype(np.uint32)


# =============================================================================================
# Hiệu chuẩn nhanh
# =============================================================================================
def matchings(pairs):
    """Chia các cặp qubit thành vài nhóm, trong mỗi nhóm không cặp nào chung qubit (Tuna-17: 4 nhóm)."""
    import rustworkx as rx
    g = rx.PyGraph()
    g.add_nodes_from(range(1 + max(max(p) for p in pairs)))
    g.add_edges_from([(a, b, None) for a, b in pairs])
    try:
        color = rx.graph_bipartite_edge_color(g)
    except Exception:                                  # sơ đồ không chia được hai phía
        color = rx.graph_misra_gries_edge_color(g)
    groups = {}
    for e, c in color.items():
        groups.setdefault(c, []).append(tuple(sorted(g.get_edge_endpoints_by_index(e))))
    return [sorted(groups[c]) for c in sorted(groups)]


def patterns(chip):
    """Qubit nào được lật trong bốn mạch đo lỗi đọc: không qubit nào, mọi qubit, và hai mẫu bàn cờ. Lỗi đọc của một qubit
    thay đổi theo trạng thái các qubit bên cạnh, nên mỗi qubit được đo khi láng giềng ở 0 và khi láng giềng ở 1."""
    import rustworkx as rx
    g = rx.PyGraph()
    g.add_nodes_from(range(chip.n))
    g.add_edges_from([(a, b, None) for a, b in chip.pairs])
    color = rx.two_color(g) or {q: q % 2 for q in range(chip.n)}
    side = np.array([color[q] for q in range(chip.n)], dtype=bool)
    return np.array([np.zeros(chip.n, dtype=bool), np.ones(chip.n, dtype=bool), side, ~side])


def calibration_circuits(chip):
    """Bốn mạch đo lỗi đọc (patterns), rồi với từng nhóm cặp: quay 90 độ, CAL_DEPTH cz liên tiếp (bằng đơn vị), quay về."""
    def blank(name):
        return QuantumCircuit(QuantumRegister(chip.n, 'q'), ClassicalRegister(chip.n, 'b'), name=name)
    out = []
    for flip, name in zip(patterns(chip), ('tat_ca_0', 'tat_ca_1', 'ban_co_a', 'ban_co_b')):
        c = blank(name)
        for q in np.flatnonzero(flip):
            c.ry(np.pi, int(q))
        out.append(c)
    for k, group in enumerate(matchings(chip.pairs)):
        c = blank('cz_nhom_' + str(k))
        used = [q for p in group for q in p]
        c.ry(np.pi / 2, used)
        for _ in range(CAL_DEPTH):
            for p in group:
                c.cz(*p)
        c.ry(-np.pi / 2, used)
        out.append(c)
    for c in out:
        c.barrier()
        c.measure(range(chip.n), range(chip.n))
    return out


def read_calibration(chip, strings):
    """Chuỗi bit của các mạch calibration_circuits -> (p01, p10, lỗi cz từng cặp)."""
    bits, flip = [(integers(ss)[:, None] >> np.arange(chip.n)) & 1 for ss in strings], patterns(chip)
    ones = np.array([b.mean(axis=0) for b in bits[:len(flip)]])                    # tỉ lệ đọc ra 1, mạch x qubit
    p01 = np.clip((ones * ~flip).sum(axis=0) / (~flip).sum(axis=0), 1e-4, 0.45)
    p10 = np.clip(((1 - ones) * flip).sum(axis=0) / flip.sum(axis=0), 1e-4, 0.45)
    cz = {}
    for group, b in zip(matchings(chip.pairs), bits[len(flip):]):
        for p in group:
            cnt = np.bincount(b[:, p[0]] + 2 * b[:, p[1]], minlength=4).astype(float)
            p00 = mitigate_readout(cnt, 2, p01[list(p)], p10[list(p)])[0] / cnt.sum()
            keep = np.clip((p00 - 0.25) / 0.75, 1e-3, 1.0) ** (1.0 / CAL_DEPTH)      # phần tín hiệu còn lại sau mỗi cz
            cz[p] = float(np.clip(0.75 * (1 - keep), 5e-4, 0.5))
    return p01, p10, cz


# =============================================================================================
# Kết nối tới Quantum Inspire
# =============================================================================================
class Full(Exception):
    """Hàng đợi của tài khoản đã đầy."""


class Gone(Exception):
    """Máy chủ không còn lượt gửi này."""


def _kind(exc):
    """Phân loại lỗi của thư viện mà không cần import nó: 'login', 'full', 'gone', 'refused', 'net' (tạm thời), 'other'."""
    status, text = getattr(exc, 'status', None), str(exc)
    expired = status == 403 and 'expired' in text.lower()      # mã truy cập quá hạn được trả lời bằng 403, không phải 401
    if type(exc).__name__ == 'AuthorisationError' or status == 401 or expired or 'using the CLI' in text:
        return 'login'
    if isinstance(exc, Full) or status == 429:
        return 'full'
    if isinstance(exc, Gone) or status == 404 or 'No (batch)job' in text:
        return 'gone'
    if status is not None and 400 <= status < 500:
        return 'refused'
    net = isinstance(exc, OSError) or status is not None or any(t.__name__ == 'ClientError' for t in type(exc).__mro__)
    return 'net' if net else 'other'


def _text(exc):
    """Lời giải thích ngắn của máy chủ, bỏ phần đầu thư HTTP."""
    return (type(exc).__name__ + ': ' + str(getattr(exc, 'body', None) or exc)).replace('\n', ' ')[:200]


def _read_login(only_if_new=False):
    """Đọc lại mã đăng nhập trên đĩa: một cửa sổ lệnh khác có thể vừa làm mới nó. Mã làm mới chỉ dùng được một lần, dùng lại
    mã cũ thì máy chủ huỷ cả lần đăng nhập, nên Client gọi hàm này trước mỗi việc."""
    try:
        from qi2_shared import client, settings
        stamp = settings.API_SETTINGS_PATH.stat().st_mtime_ns
        if not only_if_new or stamp != getattr(_read_login, 'stamp', None):
            client.connect()
            _read_login.stamp = stamp
    except Exception:                                  # chưa cài thư viện, chưa đăng nhập, mất mạng: lần gọi sau sẽ báo
        pass


def ask(fn, tries=6, wait=10.0):
    """Gọi mạng; lỗi tạm thời thì chờ rồi thử lại. Mất mạng hẳn hoặc hết hạn đăng nhập: Lost, lượt đã gửi vẫn còn."""
    k, fresh = 0, False
    while True:
        try:
            return fn()
        except Stop:
            raise
        except Exception as exc:
            kind = _kind(exc)
            if kind == 'login' and not fresh:
                fresh = True
                _read_login()
                continue
            if kind == 'login':
                raise Lost('hết hạn đăng nhập Quantum Inspire. ' + LOGIN + ', rồi chạy lại đúng lệnh này.')
            if kind == 'full':
                raise Full(_text(exc))
            if kind == 'gone':
                raise Gone(_text(exc))
            if kind == 'refused':
                raise Stop('Quantum Inspire từ chối yêu cầu (' + _text(exc) + '). ' + (
                    'Có thể tài khoản chưa được duyệt để chạy máy này: xem thông báo ở compute.quantum-inspire.com, hoặc '
                    'hỏi support@quantum-inspire.com.' if getattr(exc, 'status', None) == 403 else ''))
            if kind == 'other':
                raise Stop('lỗi lạ khi gọi Quantum Inspire (' + _text(exc) + '). Lượt đã gửi vẫn còn trên máy chủ.')
            k += 1
            if k == tries:
                raise Lost('mất kết nối với Quantum Inspire (' + _text(exc) + '). Lượt đã gửi vẫn còn trên máy chủ; chạy lại '
                           'đúng lệnh này để lấy kết quả.')
            time.sleep(wait)


def _certificates():
    """Python tải từ python.org cho macOS không có sẵn chứng chỉ gốc, nên mọi lời gọi https báo CERTIFICATE_VERIFY_FAILED.
    Dùng bộ chứng chỉ của certifi, đi kèm thư viện requests."""
    if sys.platform == 'darwin' and not os.environ.get('SSL_CERT_FILE'):
        import certifi
        os.environ['SSL_CERT_FILE'] = certifi.where()


def provider():
    """Danh sách máy của Quantum Inspire; báo rõ khi chưa cài thư viện hoặc chưa đăng nhập."""
    _certificates()
    try:
        from qiskit_quantuminspire.qi_provider import QIProvider
    except ImportError:
        raise Stop('chưa cài thư viện Quantum Inspire. Chạy lệnh: pip install -r requirements-qi.txt')
    logging.disable(logging.WARNING)                   # thư viện cảnh báo về cổng của các máy khác, không liên quan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return QIProvider()
    except Exception as exc:
        if _kind(exc) == 'login':
            raise Stop('chưa đăng nhập Quantum Inspire, hoặc đăng nhập đã hết hạn. ' + LOGIN)
        raise Stop('không gọi được Quantum Inspire (' + _text(exc) + '). Kiểm tra mạng rồi thử lại.')
    finally:
        logging.disable(logging.NOTSET)


def _describe(b):
    """Thông tin một máy, lấy từ dịch vụ."""
    return {'name': b.name, 'status': b.status.value, 'hardware': b.is_hardware, 'qubits': b.nqubits, 'pairs': b.topology,
            'max_shots': b.max_number_of_shots, 'batch': b.max_jobs_per_batch_job, 'queue': b.batchjobs_per_queue_limit,
            'message': '; '.join(m.content for m in b.messages.values() if m.content)}


def _waiting(backend_id):
    """Hàng đợi chung của một máy, của mọi người dùng, thành một câu ngắn; None nếu dịch vụ không cho biết."""
    try:
        from compute_api_client import ApiClient, BackendTypesApi
        from qi2_shared.client import config
        from qi2_shared.utils import run_async

        async def get():
            async with ApiClient(config()) as api:
                return await BackendTypesApi(api).read_backend_type_queue_backend_types_id_queue_get(backend_id)
        q = run_async(get())
    except Exception:
        return None
    if not q.number_of_jobs_in_queue:
        return 'hàng đợi trống'
    return str(q.number_of_jobs_in_queue) + ' job đang chờ, job lâu nhất đã chờ ' + _minutes(q.max_wait_time_in_queue_secs)


class Client:
    """Mọi lời gọi mạng của việc gửi mạch nằm ở đây; LocalClient có cùng các hàm nhưng chạy tại máy."""
    STEPS = ('_create_batch_job', '_create_algorithm', '_create_commit', '_create_file', '_create_job', '_enqueue_batch_job')

    def __init__(self, name='Tuna-17'):
        p = provider()
        names = {b.name.lower().replace(' ', '-').replace('_', '-'): b for b in p.backends()}
        want = {'qx': 'qx-emulator', 'tuna17': 'tuna-17'}.get(name.lower(), name.lower().replace(' ', '-').replace('_', '-'))
        names = {k: b for k, b in names.items() if k.startswith(('tuna', 'qx'))}     # Ry emulator không có cz và phép đo
        if want not in names:
            raise Stop('không có máy ' + name + '. Các máy chạy được: ' + ', '.join(b.name for b in names.values()))
        self.backend, self.project, self.Job = names[want], None, self._job_class()

    def info(self):
        _read_login(only_if_new=True)
        return {**_describe(ask(self.backend.get_backend_type)), 'waiting': _waiting(self.backend.id)}

    def _job_class(self):
        """QIJob của thư viện, thêm hai điều: cả lần chạy nằm trong một project, và rớt mạng khi đang gửi thì thử lại
        đúng bước đó. Gửi lại từ đầu sẽ bỏ quên một lượt gửi dở trên máy chủ, mà lượt đó vẫn chiếm chỗ trong hàng đợi."""
        from qiskit_quantuminspire.qi_jobs import QIJob
        client = self

        class Job(QIJob):
            async def _create_project(self, api, owner):
                if client.project is None:
                    client.project = await super()._create_project(api, owner)
                return client.project

        def patient(step):
            async def call(*args, **kwargs):
                for pause in (2, 5, 10, None):
                    try:
                        return await step(*args, **kwargs)
                    except Exception as exc:
                        if pause is None or _kind(exc) != 'net':
                            raise
                        await asyncio.sleep(pause)
            return call
        for name in self.STEPS:
            setattr(Job, name, patient(getattr(QIJob, name)))
        return Job

    def _job(self, circuits):
        job = self.Job(run_input=circuits, backend=self.backend)
        job.program_name = 'QkMeans ' + time.strftime('%Y-%m-%d %H:%M')
        return job

    def submit(self, circuits, shots):
        _read_login(only_if_new=True)
        self.backend.set_options(shots=int(shots), memory=True)
        job = self._job(list(circuits))
        job.submit()
        return int(job.batch_job_id), [int(c.job_id) for c in job.circuits_run_data]

    def state(self, batch):
        """'queued', 'running' hoặc 'done'."""
        _read_login(only_if_new=True)
        job = self._job([])
        job.batch_job_id = batch
        return job.status().name.lower()

    def results(self, batch, jobs):
        """Mỗi mạch một dict: strings (chuỗi bit từng shot), seconds, error."""
        from qi2_shared.utils import run_async
        job = self._job([QuantumCircuit(1, 1) for _ in jobs])
        job.batch_job_id = batch
        for c, j in zip(job.circuits_run_data, jobs):
            c.job_id = j
        run_async(job._fetch_job_results())
        out = []
        for c, j in zip(job.circuits_run_data, jobs):
            r = c.results
            if r is None or not r.shots_done:
                out.append({'strings': None, 'seconds': 0.0, 'error': (c.system_message or {}).get('message') or 'không có kết quả'})
                continue
            strings = r.raw_data
            if not strings:                            # máy không trả từng shot: trải số đếm theo thứ tự ngẫu nhiên cố định
                strings = np.random.default_rng(j).permutation(np.repeat(list(r.results), list(map(int, r.results.values())))).tolist()
            out.append({'strings': strings, 'seconds': float(r.execution_time_in_seconds or 0.0), 'error': None})
        return out


# =============================================================================================
# Máy thật
# =============================================================================================
class QIDevice(Device):
    """Gửi các mạch còn thiếu lên Quantum Inspire, mỗi lượt tối đa 5 mạch. Mã lượt được ghi ngay khi gửi, nên có thể
    tắt máy rồi chạy lại đúng lệnh để lấy kết quả. Mạch hỏng được gửi lại một lần."""
    MAX_CIRCUITS = 10 ** 9                             # việc chia lượt làm trong run
    PENDING = 3                                        # số lượt nằm trong hàng đợi cùng lúc (dịch vụ cho tối đa 5)
    POLL = 10.0                                        # giây giữa hai lần hỏi
    FRESH = 45 * 60                                    # hiệu chuẩn cũ hơn thế này (giây) thì đo lại
    PATIENCE = 3600                                    # chờ tối đa bao lâu (giây) khi hàng đợi của tài khoản đầy

    def __init__(self, store, client, calibrate=True):
        super().__init__(store)
        self.client, self.info, self.calibrated = client, client.info(), None
        self.name = self.info['name'].replace(' ', '-')
        self.batch, self.max_shots = self.info['batch'], self.info['max_shots']
        self.chip = Chip(self.info['qubits'], self.info['pairs'], step=STEP if 'Tuna' in self.name else None)
        self.use_calibration, self.flying = calibrate and self.info['hardware'], Counter()

    def say(self, text):
        print('[' + self.name + '] ' + text, flush=True)

    def seconds(self, level, circuits):
        return circuits * (SECONDS_PER_CIRCUIT + SECONDS_PER_SHOT * level)

    def resume(self):
        """Lấy kết quả các lượt đã gửi ở lần chạy trước; mạch hỏng hoặc lượt không còn trên máy chủ sẽ được gửi lại sau.
        Khi máy ngoại tuyến thì chỉ lấy các lượt đã chạy xong rồi dừng: lượt gửi thêm sẽ nằm chờ tới khi máy mở lại."""
        offline = self.info['status'] == 'offline'
        for rec in [r for r in self.store.jobs if r['status'] == 'sent']:
            if not rec['keys']:                        # lượt hiệu chuẩn cũ: sẽ đo lại
                rec['status'] = 'lost'
                continue
            if offline and not self.finished(rec):
                continue
            self.say('lấy lại lượt ' + str(rec['job_id']) + ' (' + rec['what'] + ')')
            bad = self.collect(rec)
            if bad:
                self.say(str(len(bad)) + ' mạch của lượt này không có kết quả, sẽ gửi lại')
        if offline:
            raise Stop(offline_text(self.info))

    def finished(self, rec):
        try:
            return ask(lambda: self.client.state(rec['job_id'])) == 'done'
        except Gone:
            return True                                # collect sẽ ghi nhận là mất

    def run(self, groups):
        todo = deque()
        for tag, level, items in groups:               # máy giới hạn số shot mỗi mạch: chia thành nhiều phần
            for shots in [self.max_shots] * (level // self.max_shots) + [level % self.max_shots] * (level % self.max_shots > 0):
                todo.extend((tag, shots, items[i:i + self.batch]) for i in range(0, len(items), self.batch))
        waiting, retried, done, total, t0, problem = deque(), set(), 0, len(todo), time.time(), None
        while todo or waiting:
            while todo and len(waiting) < self.PENDING:
                try:
                    waiting.append((self.submit(*todo[0]), todo[0]))
                    todo.popleft()
                except Full:
                    if waiting:
                        break
                    self.queue_full()
            rec, (tag, level, items) = waiting.popleft()
            bad = self.collect(rec)
            done += 1
            left = (time.time() - t0) / done * (total - done)
            self.say('xong ' + str(done) + '/' + str(total) + ' lượt (' + rec['what'] + ', ' + str(rec['circuits']) + ' mạch x '
                     + str(level) + ' shot)' + (', còn khoảng ' + _minutes(left) if total > done else ''))
            again = [(k, r) for k, r in items if k in bad and k not in retried]
            if again:
                retried |= {k for k, _ in again}
                todo.appendleft((tag, level, again))
                total += 1
            elif bad:
                problem = Stop('mạch hỏng hai lần liên tiếp trên ' + self.name + ': ' + rec['errors'][-1] + '. Chạy lại đúng lệnh này để '
                               'thử tiếp; phần đã đo vẫn được giữ.')
        if problem is not None:
            raise problem

    def queue_full(self, step=30.0):
        """Hàng đợi của tài khoản đầy vì các lượt khác (ví dụ gửi từ trang web): chờ tới khi có chỗ."""
        self.full_since = getattr(self, 'full_since', None) or time.time()
        if time.time() - self.full_since > self.PATIENCE:
            raise Stop('hàng đợi của tài khoản đã đầy ' + str(self.info['queue']) + ' lượt suốt ' + _minutes(self.PATIENCE)
                       + '. Mở compute.quantum-inspire.com xem các job đang chờ, rồi chạy lại đúng lệnh này.')
        self.say('hàng đợi của tài khoản đang đầy, chờ ' + str(round(step)) + ' giây')
        time.sleep(min(step, 3 * self.POLL))

    def send(self, what, circuits, shots, rec):
        """Gửi một lượt và ghi mã lượt xuống đĩa ngay."""
        batch, jobs = ask(lambda: self.client.submit(circuits, shots), tries=2)
        self.full_since = None
        rec.update({'job_id': batch, 'jobs': jobs, 'status': 'sent', 'sent_at': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.store.jobs.append(rec)
        self.store.save(with_shots=False)
        return rec

    def submit(self, tag, level, items):
        self.calibrate()
        made = self.chip.compile([r['builder'](r['job']) for _, r in items])
        for (key, _), (c, where) in zip(items, made):
            self.store.info[key] = self.chip.info(c, where)
        rec = self.book(tag, level, items)
        rec['start'] = [a + self.flying[k] for a, k in zip(rec['start'], rec['keys'])]
        rec['qubits'] = [list(map(int, where)) for _, where in made]
        try:
            self.send(rec['what'], [c for c, _ in made], level, rec)
        except (Full, Stop):
            self.sent.pop()
            raise
        self.flying.update({k: level for k in rec['keys']})
        return rec

    def wait(self, rec):
        told, pause = time.time(), 60
        while True:
            state = ask(lambda: self.client.state(rec['job_id']), wait=self.POLL)
            if state == 'done':
                return
            if time.time() - told > pause:             # báo sau 1, 2, 4, 8 phút, rồi mỗi 10 phút
                told, pause = time.time(), min(2 * pause, 600)
                self.say('lượt ' + str(rec['job_id']) + (' đang chạy' if state == 'running' else ' đang chờ (máy '
                         + situation(self.client.info()) + ')') + '. Có thể Ctrl+C, chạy lại đúng lệnh này sau')
            time.sleep(self.POLL)

    def collect(self, rec):
        """Chờ một lượt rồi cất shot vào kho. Trả về mã các mạch không có kết quả."""
        bad = []
        try:
            self.wait(rec)
            res = ask(lambda: self.client.results(rec['job_id'], rec['jobs']), wait=self.POLL)
        except Gone:
            rec['status'], res, bad = 'lost', [], list(rec['keys'])
            rec.setdefault('errors', []).append('máy chủ không còn lượt này')
        for n, r in enumerate(res):
            if r['error']:
                bad.append(rec['keys'][n])
                rec.setdefault('errors', []).append(str(r['error'])[:300])
            else:
                self.store.add(rec['keys'][n], outcomes(r['strings'], rec['qubits'][n]), at=rec['start'][n])
        for k in rec['keys']:
            self.flying[k] = max(0, self.flying[k] - rec['shots_per_circuit'])
        if rec['status'] != 'lost':
            rec['qpu_seconds'] = round(sum(r['seconds'] for r in res), 2)
            rec['status'] = 'partial' if bad else 'done'
        self.store.save()
        return bad

    def calibrate(self):
        """Đo lỗi đọc và lỗi cz rồi cập nhật sơ đồ chip; dùng lại số đo gần đây nếu còn mới."""
        if not self.use_calibration or (self.calibrated and time.time() - self.calibrated < self.FRESH):
            return
        last = self.store.calibration[-1] if self.store.calibration else None
        if last is None or time.time() - last['at'] > self.FRESH or last['depth'] != CAL_DEPTH:
            last = self._measure_chip()
            if last is None:
                self.calibrated = time.time()          # không đo được: giữ số cũ, lát nữa thử lại
                return
        self.chip = Chip(self.chip.n, self.chip.pairs, self.chip.step, last['p01'], last['p10'],
                         {tuple(p): e for p, e in last['cz']})
        self.calibrated = last['at']

    def _measure_chip(self):
        circuits = calibration_circuits(self.chip)
        self.say('hiệu chuẩn: ' + str(len(circuits)) + ' mạch nhỏ, khoảng 1-3 phút')
        recs, strings = [], []
        for i in range(0, len(circuits), self.batch):
            part = circuits[i:i + self.batch]
            rec = {'what': 'hiệu chuẩn', 'circuits': len(part), 'shots_per_circuit': CAL_SHOTS, 'keys': [], 'start': [],
                   'qpu_seconds_est': round(self.seconds(CAL_SHOTS, len(part)), 1)}
            while True:
                try:
                    recs.append(self.send('hiệu chuẩn', part, CAL_SHOTS, rec))
                    break
                except Full:
                    self.queue_full()
        for rec in recs:
            try:
                self.wait(rec)
                res = ask(lambda: self.client.results(rec['job_id'], rec['jobs']), wait=self.POLL)
            except Gone:
                res = [{'strings': None, 'seconds': 0.0, 'error': 'máy chủ không còn lượt này'}]
            rec['status'], rec['qpu_seconds'] = 'done', round(sum(r['seconds'] for r in res), 2)
            strings += [r['strings'] for r in res]
            if any(r['error'] for r in res):
                rec['status'] = 'partial'
                self.store.save(with_shots=False)
                self.say('hiệu chuẩn không thành công (' + str(next(r['error'] for r in res if r['error']))[:200] + '), dùng sai số mặc định')
                return None
        p01, p10, cz = read_calibration(self.chip, strings)
        out = {'at': time.time(), 'time': time.strftime('%Y-%m-%d %H:%M'), 'depth': CAL_DEPTH, 'p01': p01.round(5).tolist(),
               'p10': p10.round(5).tolist(), 'cz': [[list(p), round(e, 5)] for p, e in sorted(cz.items())]}
        self.store.calibration.append(out)
        self.store.save(with_shots=False)
        err = (p01 + p10) / 2
        self.say('lỗi đọc trung vị ' + _pc(np.median(err)) + ', xấu nhất qubit ' + str(int(err.argmax())) + ' (' + _pc(err.max())
                 + '); lỗi cz trung vị ' + _pc(np.median(list(cz.values()))) + ', xấu nhất cặp ' + '-'.join(map(str, max(cz, key=cz.get)))
                 + ' (' + _pc(max(cz.values())) + ')')
        return out


def _pc(x):
    return ('%.1f%%' % (100 * x)).replace('.', ',')


def _minutes(s):
    return str(max(1, round(s / 60))) + ' phút' if s < 5400 else ('%.1f giờ' % (s / 3600)).replace('.', ',')


# =============================================================================================
# Giả lập Tuna-17
# =============================================================================================
def pieces(circuit):
    """Tách mạch thành các phần không nối với nhau bằng cz. Mỗi phần giữ nguyên số hiệu qubit và bit, nên mô phỏng từng
    phần rồi ghép lại đúng bằng mô phỏng cả mạch, mà nhanh hơn nhiều khi mạch dùng cả chip."""
    root = list(range(circuit.num_qubits))

    def find(q):
        while root[q] != q:
            q = root[q]
        return q
    ops = [(i.operation, [circuit.find_bit(b).index for b in i.qubits], [circuit.find_bit(b).index for b in i.clbits])
           for i in circuit.data if i.operation.name != 'barrier']
    for _, q, _ in ops:
        if len(q) == 2:
            root[find(q[0])] = find(q[1])
    out = {}
    for op, q, c in ops:
        part = out.setdefault(find(q[0]), QuantumCircuit(*circuit.qregs, *circuit.cregs))
        part.append(op, q, c)
    return list(out.values())


class Model:
    """Aer với mô hình nhiễu của một chip: khử cực sau mỗi cz và ry, lỗi đọc từng qubit."""

    def __init__(self, chip):
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        nm = NoiseModel(basis_gates=['rz', 'ry', 'cz'])
        for q in range(chip.n):
            nm.add_quantum_error(depolarizing_error(2 * chip.ry, 1), 'ry', [q])
            a, b = chip.p01[q], chip.p10[q]
            nm.add_readout_error(ReadoutError([[1 - a, a], [b, 1 - b]]), [q])
        for p, e in chip.cz.items():
            for d in (p, p[::-1]):
                nm.add_quantum_error(depolarizing_error(min(4 * e / 3, 1.0), 2), 'cz', list(d))
        self.sim = AerSimulator(noise_model=nm)

    def run(self, circuits, shots, seed):
        """Mỗi mạch một mảng số nguyên: kết quả từng shot của cả chip, bit q là qubit q."""
        parts = [(k, p) for k, c in enumerate(circuits) for p in pieces(c)]
        res = self.sim.run([p for _, p in parts], shots=int(shots), memory=True, seed_simulator=int(seed)).result()
        out = np.zeros((len(circuits), int(shots)), dtype=np.int64)
        for i, (k, _) in enumerate(parts):
            out[k] |= integers(res.get_memory(i))
        return list(out)


def tuna17_model():
    """FakeTuna17: mức nhiễu theo số đo trên chip thật của một người dùng (10-11/2026): mỗi cz mất 3,5% tín hiệu,
    lỗi đọc khoảng 2% (0 thành 1) và 5% (1 thành 0). Số công bố của QuTech tốt hơn: cz đúng 99,1%."""
    return Chip(17, TUNA17, p01=0.02, p10=0.05, cz=0.75 * 0.0346)


class FakeTuna(Device):
    """Đúng các mạch sẽ gửi lên Tuna-17, chạy trên mô hình nhiễu FakeTuna17."""
    name = 'FakeTuna17'

    def __init__(self, store):
        super().__init__(store)
        self.chip = tuna17_model()
        self.model = Model(self.chip)

    def run(self, groups, part=12):
        for tag, level, items in groups:
            t0 = told = time.time()
            what = '[' + self.name + '] ' + ' '.join(map(str, tag)) + ': '
            self.book(tag, level, items)
            for i in range(0, len(items), part):
                some = items[i:i + part]
                made = self.chip.compile([r['builder'](r['job']) for _, r in some])
                res = self.model.run([c for c, _ in made], level, int(some[0][0][:7], 16) + self.store.have(some[0][0]))
                for (key, _), (c, where), v in zip(some, made, res):
                    self.store.add(key, outcomes(v, where))
                    self.store.info[key] = self.chip.info(c, where)
                if time.time() - told > 20 and i + part < len(items):
                    told = time.time()
                    print(what + 'mạch ' + str(i + part) + '/' + str(len(items)), flush=True)
            self.store.save()
            print(what + str(len(items)) + ' mạch x ' + str(level) + ' shot (' + str(round(time.time() - t0)) + ' giây)', flush=True)


class LocalClient:
    """Dịch vụ giả chạy tại máy, cùng các hàm với Client: dùng cho --local FakeTuna17 và cho bài kiểm. Tên mặc định là
    FakeTuna17, nên số liệu tập dượt không bao giờ mang tên máy thật."""

    def __init__(self, chip=None, name='FakeTuna17', batch=5, max_shots=131072):
        self.chip = chip or tuna17_model()
        self.model, self.jobs, self.meta = Model(self.chip), {}, (name, batch, max_shots)

    def info(self):
        name, batch, max_shots = self.meta
        return {'name': name, 'status': 'idle', 'hardware': True, 'qubits': self.chip.n, 'pairs': self.chip.pairs,
                'max_shots': max_shots, 'batch': batch, 'queue': 5, 'message': '', 'waiting': 'hàng đợi trống'}

    def submit(self, circuits, shots):
        n = 1000 + len(self.jobs)
        self.jobs[n] = (list(circuits), int(shots))
        return n, [10 * n + k for k in range(len(circuits))]

    def state(self, batch):
        if batch not in self.jobs:
            raise Gone('không có lượt ' + str(batch))
        return 'done'

    def results(self, batch, jobs):
        circuits, shots = self.jobs[batch]
        return [{'strings': [format(x, '0' + str(self.chip.n) + 'b') for x in v], 'error': None,
                 'seconds': SECONDS_PER_CIRCUIT + SECONDS_PER_SHOT * shots} for v in self.model.run(circuits, shots, batch)]


# =============================================================================================
# Các lệnh login, check, test
# =============================================================================================
def login():
    """Mở trang đăng nhập và chờ người dùng xác nhận; thư viện lưu mã đăng nhập ở thư mục .quantuminspire của người dùng.
    Luôn đăng nhập lại từ đầu: lệnh qi login không kèm --force chỉ làm mới mã cũ, mã cũ hỏng thì không cứu được."""
    _certificates()
    try:
        from quantuminspire.api import Api
    except ImportError:
        raise Stop('chưa cài thư viện Quantum Inspire. Chạy lệnh: pip install -r requirements-qi.txt')
    try:
        Api().login(force=True)
    except KeyboardInterrupt:
        raise Stop('đã ngừng chờ, chưa đăng nhập.')
    except Exception as exc:
        raise Stop('chưa đăng nhập được (' + _text(exc) + '). Kiểm tra mạng rồi chạy lại: python hardware.py login')


STATUS = {'offline': 'ngoại tuyến', 'idle': 'rảnh', 'executing': 'đang chạy', 'calibrating': 'đang hiệu chuẩn',
          'benchmarking': 'đang tự kiểm tra'}


def situation(info):
    """Trạng thái và hàng đợi của một máy, thành một câu."""
    return '; '.join(filter(None, (STATUS.get(info['status'], info['status']), info.get('waiting'), info['message'])))


def offline_text(info):
    """Câu báo máy đang ngoại tuyến, kèm lý do nếu dịch vụ có nêu."""
    return info['name'] + ' đang ngoại tuyến' + (' (' + info['message'] + ')' if info['message'] else '') + (
        ', nên không gửi gì. Xem máy nào đang mở: python hardware.py check')


def check():
    """In các máy của Quantum Inspire: trạng thái, hàng đợi, giới hạn."""
    lines = []
    for b in sorted(provider().backends(), key=lambda b: (not b.name.startswith('Tuna'), -b.num_qubits)):
        d = _describe(ask(b.get_backend_type))         # lời gọi này cần đăng nhập, danh sách máy ở trên thì không
        line = [STATUS.get(d['status'], d['status'])]
        if d['status'] != 'offline':
            line += [_waiting(b.id) or 'không rõ hàng đợi', 'mỗi lượt tối đa ' + str(d['batch']) + ' mạch', 'mỗi mạch tối đa '
                     + str(d['max_shots']) + ' shot']
        lines.append('  ' + d['name'].ljust(12) + ('máy thật' if d['name'].startswith('Tuna') else 'giả lập').ljust(9)
                     + str(d['qubits']).rjust(3) + ' qubit  ' + '; '.join(line + ([d['message']] if d['message'] else [])))
    print('Đã đăng nhập Quantum Inspire. Các máy:')
    print('\n'.join(lines))
    print('Chạy thử 5 mạch nhỏ: python hardware.py test')


def self_test(client, example, shots=1024):
    """Gửi một lượt 5 mạch nhỏ, so với kết quả phải có. example: (mạch A+B+C ở q1:1, phân bố đúng của nó)."""
    info = client.info()
    if info['status'] == 'offline':
        raise Stop(offline_text(info))
    chip = Chip(info['qubits'], info['pairs'], step=STEP if 'Tuna' in info['name'] else None)
    n, pair = chip.n, chip.pairs[len(chip.pairs) // 2]
    flip = [q for q in (1, 5, 6, 12) if q < n]

    def blank():
        return QuantumCircuit(QuantumRegister(n, 'q'), ClassicalRegister(n, 'b'))
    zero, some, angle, bell = blank(), blank(), blank(), blank()
    some.ry(np.pi, flip)
    angle.ry(np.pi / 3, range(n))
    bell.ry(np.pi / 2, pair)
    bell.cz(*pair)
    bell.ry(-np.pi / 2, pair[1])
    for c in (zero, some, angle, bell):
        c.barrier()
        c.measure(range(n), range(n))
    (mine, where), = chip.compile([example[0]])
    circuits = [zero, some, angle, bell, mine]
    for c, name in zip(circuits, ('tat_ca_0', 'lat_vai_qubit', 'quay_60_do', 'bell', 'mot_mach_ABC')):
        c.name = name
    print(info['name'] + ': ' + situation(info))
    print('Gửi 5 mạch nhỏ, mỗi mạch ' + str(shots) + ' shot...', flush=True)
    t0 = time.time()
    batch, jobs = ask(lambda: client.submit(circuits, shots), tries=2)
    print('Đã gửi lượt ' + str(batch) + '. Đang chờ kết quả, thường 1-3 phút nếu hàng đợi trống.', flush=True)
    told = time.time()
    while ask(lambda: client.state(batch)) != 'done':
        if time.time() - told > 60:
            told = time.time()
            print('  vẫn đang chờ (' + _minutes(told - t0) + ')', flush=True)
        time.sleep(QIDevice.POLL)
    res = ask(lambda: client.results(batch, jobs))
    for r, c in zip(res, circuits):
        if r['error']:
            raise Stop('mạch ' + c.name + ' hỏng trên máy: ' + str(r['error'])[:300])
    bits = [(integers(r['strings'])[:, None] >> np.arange(n)) & 1 for r in res]
    ones = [b.mean(axis=0) for b in bits]
    same = float((bits[3][:, pair[0]] == bits[3][:, pair[1]]).mean())
    cnt = np.bincount(outcomes(res[4]['strings'], where), minlength=len(example[1])) / len(res[4]['strings'])
    tvd = float(0.5 * np.abs(cnt - example[1]).sum())
    off = [q for q in range(n) if q not in flip]
    rows = [('Mọi qubit ở 0: tỉ lệ đọc nhầm thành 1, trung vị', np.median(ones[0]), 'dưới 0,10', np.median(ones[0]) < 0.10),
            ('Lật qubit ' + ', '.join(map(str, flip)) + ': đọc ra 1, trung vị', np.median(ones[1][flip]), 'trên 0,60', np.median(ones[1][flip]) > 0.60),
            ('  các qubit khác đọc ra 1, trung vị', np.median(ones[1][off]), 'dưới 0,10', np.median(ones[1][off]) < 0.10),
            ('Quay ry 60 độ: tỉ lệ đọc ra 1, trung vị (đúng: 0,25)', np.median(ones[2]), '0,18-0,34', 0.18 < np.median(ones[2]) < 0.34),
            ('Cặp rối ' + '-'.join(map(str, pair)) + ': hai qubit giống nhau (đúng: 1)', same, 'trên 0,75', same > 0.75),
            ('Một mạch A+B+C thật: khoảng cách tới phân bố đúng', tvd, 'dưới 0,25', tvd < 0.25)]
    print('\n' + 'Phép thử'.ljust(66) + 'Đo được  Cần đạt')
    for name, v, need, ok in rows:
        print(name.ljust(66) + ('%.3f' % v).replace('.', ',').ljust(9) + need.ljust(12) + ('đạt' if ok else 'KHÔNG ĐẠT'))
    road, calm = all(r[3] for r in rows[:4]), all(r[3] for r in rows[4:])      # bốn dòng đầu: đường gửi; hai dòng cuối: độ nhiễu
    print('\nThời gian: ' + _minutes(time.time() - t0) + ', máy chạy ' + str(round(sum(r['seconds'] for r in res), 1)).replace('.', ',') + ' giây.')
    if not road:
        print('Bốn dòng đầu phải đạt cả. Chạy lại sau vài giờ; nếu vẫn không đạt thì có thể máy đã đổi cách trả kết quả: gửi lại '
              'bảng này để kiểm tra.')
    elif not calm:
        print('Đường gửi đúng, nhưng chỗ vừa thử trên chip đang nhiễu. Lệnh real tự đo lỗi từng qubit và tránh chỗ xấu nên vẫn '
              'chạy được: python hardware.py real')
    else:
        print('Máy và đường gửi đều hoạt động đúng. Chạy thật: python hardware.py real')
    return road


def estimate(sent):
    """In số lượt và khoảng thời gian cho kế hoạch sent (danh sách rec của ExactDevice)."""
    batches = sum(-(-r['circuits'] // 5) for r in sent)
    batches += 2 * max(1, round(batches * SECONDS_PER_BATCH[1] / QIDevice.FRESH))             # hiệu chuẩn: 2 lượt mỗi 45 phút
    lo, hi = (batches * s for s in SECONDS_PER_BATCH)
    run = sum(r['circuits'] * (SECONDS_PER_CIRCUIT + SECONDS_PER_SHOT * r['shots_per_circuit']) for r in sent)
    print('Trên Quantum Inspire: ' + str(batches) + ' lượt kể cả hiệu chuẩn, mỗi lượt tối đa 5 mạch. Riêng chạy mạch khoảng '
          + _minutes(run) + '; kể cả biên dịch và nạp xung: ' + _minutes(lo) + ' tới ' + _minutes(hi) + ', chưa tính hàng đợi. Miễn phí.')


def local_or_remote(a):
    """Client của lệnh real và test."""
    return LocalClient() if a.local else Client(a.device)
