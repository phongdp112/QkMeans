"""q-k-Means của Poggiali et al. (TCS 2024) với ba cấu trúc và các hướng cải tiến.

conf['quantization']: 1 = q1:1 (một mạch cho mỗi cặp bản ghi–tâm), 2 = q1:k (một mạch cho mỗi bản ghi,
mọi tâm trong chồng chập), 3 = qM:k (một mạch cho M1 bản ghi và mọi tâm).

conf['pipeline'] chọn hướng cải tiến; 'original' là pipeline gốc. Ghép hướng bằng dấu '+':
    A    giải mã khoảng cách Euclid từ cả n0 và n1 của từng ô, dùng chuẩn cổ điển (thay bước giải mã)
    B    chồng chập đều đúng K tâm, M1 bản ghi, N đặc trưng (thay Hadamard, bỏ ô đệm)
    C    bộ nạp thay chuỗi mcry của FF-QRAM: C (= C:amplitude), C:ucry, C:cap
    D    phân bổ shot thích ứng: chạy theo vòng, loại tâm khi khoảng tin cậy tách hẳn
    E    giảm dữ liệu trước phần lượng tử: E (= E:codebook), E:pca, E:pca,codebook
    RM   khử lỗi đọc trên số đếm (chỉ có tác dụng trên backend có nhiễu)
Ví dụ: 'A', 'A+B+C', 'A+B+C+D', 'C:ucry', 'A+C+RM'.

Phần giữ nguyên của code gốc: mạch FF-QRAM (QRAM.py), thứ tự thanh ghi và bit đo, luật giải mã
(q1:1: d = sqrt(4 - 4 n0/(n0+n1)), argmin; q1:k: argmax số đếm a = 0, ô đệm thắng thì gán cụm 0;
qM:k: ô có nghĩa có số đếm lớn nhất), luật shot (1024 mỗi cặp; K*1024 mỗi mạch q1:k; K*M1*1024 mỗi
mạch qM:k, chặn 500.000), cập nhật tâm (trung bình trong không gian z-score, cụm rỗng giữ tâm cũ),
luật dừng (chuẩn Frobenius của hiệu tâm đã nhúng < sc_tresh, hoặc max_iterations vòng).

Lỗi của code gốc đã sửa cho mọi pipeline (kể cả 'original'): chuẩn của tâm được tính lại đúng ở mỗi
vòng (code gốc ghi đè thành 1 từ vòng 2), mảng tâm ban đầu không bị sửa tại chỗ, bộ mô phỏng có hạt giống.
"""
import math
import time

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from scipy import stats as sst
from sklearn import metrics
from sklearn.cluster import kmeans_plusplus

from QRAM import (Layout, buildCentroidState, buildVectorsState, cell_vectors, encode_amplitude, encode_cap,
                  encode_ucry, encodeVector, prepare_index)
from backend import DryRun, ExactBackend, cell_counts, exact_probs, make_backend, mitigate_readout
from dataset import embed, euclid_from_q, reduce_data
from utility import measures

# Cấu hình mặc định = cấu hình của bài báo và code gốc (Sec. 5.1; test.py)
DEFAULT_CONF = {
    'quantization': 1,            # 1 = q1:1, 2 = q1:k, 3 = qM:k
    'K': 3,
    'M1': None,                   # qM:k: số bản ghi mỗi mạch; None = M (như code gốc)
    'shots': None,                # None = luật của bài: 1024 / K*1024 / K*M1*1024 mỗi mạch
    'shots_base': 1024,           # số shot cho mỗi cặp bản ghi–tâm trong luật của bài
    'shots_cap': 500000,
    'sc_tresh': 1e-4,             # ngưỡng dừng (0 thì không bao giờ dừng sớm)
    'max_iterations': 5,
    'random_init_centroids': False,
    'pipeline': 'original',
    'backend': 'exact',           # exact | aer | aer_noise | fake | ibm
    'noise': {'p1': 0.0, 'p2': 0.0, 'readout': 0.0},
    'device': 'FakeKingston',
    'optimization_level': None,   # None: 1 cho aer, 3 cho fake/ibm
    'ibm': {'dry_run': True},
    'B_registers': ('c', 'm', 'i'),
    'C_loader': 'amplitude',
    'D': {'ci': 'wilson', 'z': 3.0, 'delta': 0.01, 'start_samples': 'auto', 'growth': 2.0,
          'max_samples': 'auto', 'budget_factor': 1.0, 'eps': 0.0, 'max_rounds': 12},
    'E': {'method': 'codebook', 'pca_dim': {'iris': 2, 'wine': 3}, 'codebook_size': 32},
    'track_ceiling': True,        # đo trần ở shot vô hạn và lỗi lấy mẫu mỗi vòng
    'record_tvd': False,          # ghi TVD giữa số đếm của mỗi mạch và phân bố lý tưởng (đối chiếu backend)
    'seed': 123,                  # hạt giống k-means++ và bộ lấy mẫu
}


def full_conf(conf):
    out = dict(DEFAULT_CONF)
    for k, v in (conf or {}).items():
        out[k] = ({**DEFAULT_CONF[k], **v} if isinstance(v, dict) and isinstance(DEFAULT_CONF.get(k), dict) else v)
    if out['optimization_level'] is None:
        out['optimization_level'] = 1 if out['backend'] in ('exact', 'aer', 'aer_noise') else 3
    return out


def parse_pipeline(token, conf=None):
    """'A+B+C:ucry+D' -> các cờ của pipeline."""
    conf = full_conf(conf)
    flags = {'decoder': 'paper', 'esis': (), 'loader': 'ffqram', 'adaptive': False,
             'reduction': None, 'readout_mitigation': False}
    token = (token or 'original').strip()
    if token == 'original':
        return flags
    for part in token.split('+'):
        letter, _, variant = part.strip().partition(':')
        if letter == 'A':
            flags['decoder'] = 'euclid'
        elif letter == 'B':
            flags['esis'] = tuple(conf['B_registers'])
        elif letter == 'C':
            flags['loader'] = variant or conf['C_loader']
        elif letter == 'D':
            flags['adaptive'] = True
        elif letter == 'E':
            flags['reduction'] = variant.replace(',', '+') if variant else conf['E']['method']
        elif letter == 'RM':
            flags['readout_mitigation'] = True
        else:
            raise ValueError("Hướng không hợp lệ '" + part + "' trong pipeline '" + token + "'")
    if flags['loader'] not in ('ffqram', 'ucry', 'amplitude', 'cap'):
        raise ValueError("Bộ nạp không hợp lệ trong '" + token + "' (ucry | amplitude | cap)")
    return flags


def q_hat(n0, n1):
    """Ước lượng q = P(a = 1 | ô) = n1/(n0+n1); ô chưa có mẫu cho 0,5."""
    n = n0 + n1
    return np.where(n > 0, n1 / np.maximum(n, 1e-300), 0.5)


def ci_bounds(k, n, method='wilson', z=3.0, delta=0.01):
    """Khoảng tin cậy của tỉ lệ k/n (hướng D): wilson | cp (Clopper–Pearson) | hoeffding."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1e-300), 0.5)
    if method == 'wilson':
        nn = np.maximum(n, 1.0)
        den = 1 + z * z / nn
        cen = (p + z * z / (2 * nn)) / den
        half = z / den * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn))
        lo, hi = cen - half, cen + half
    elif method == 'cp':
        lo = np.where(k > 0, sst.beta.ppf(delta / 2, k, n - k + 1), 0.0)
        hi = np.where(k < n, sst.beta.ppf(1 - delta / 2, k + 1, n - k), 1.0)
    elif method == 'hoeffding':
        half = np.sqrt(np.log(2 / delta) / (2 * np.maximum(n, 1.0)))
        lo, hi = p - half, p + half
    else:
        raise ValueError(method)
    lo = np.where(n > 0, np.clip(lo, 0, 1), 0.0)
    hi = np.where(n > 0, np.clip(hi, 0, 1), 1.0)
    return lo, hi


class QKmeans:
    def __init__(self, dataset, conf):
        self.conf = full_conf(conf)
        conf = self.conf
        self.dataset = dataset
        self.dataset_name = dataset.dataset_name
        self.preprocessing = dataset.preprocessing or 'ISP'
        self.N = dataset.N                       # số chiều của vecto đã nhúng
        self.M = dataset.M                       # số bản ghi
        self.K = conf['K']
        self.sc_tresh = conf['sc_tresh']
        self.max_iterations = conf['max_iterations']
        self.quantization = conf['quantization']
        if self.quantization not in (1, 2, 3):
            raise ValueError("quantization phải là 1 (q1:1), 2 (q1:k) hoặc 3 (qM:k)")
        self.base = int(conf['shots_base'])
        self.cap = int(conf['shots_cap'])
        self.set_shots(self.M)

        self.pipeline = conf['pipeline']
        flags = parse_pipeline(self.pipeline, conf)
        self.decoder = flags['decoder']
        self.esis = flags['esis']
        self.loader = flags['loader']
        self.adaptive = flags['adaptive']
        self.reduction = flags['reduction']
        self.readout_mitigation = flags['readout_mitigation']

        self.backend = make_backend(conf)
        self.ideal = ExactBackend()              # chỉ dùng để đo trần ở shot vô hạn
        self.rng = np.random.default_rng(conf['seed'])

        # dữ liệu làm việc (numpy): Z = z-score, X = đã nhúng; hướng E thay bằng dữ liệu đã giảm
        self.Z_full = dataset.original_df.values.astype(float)
        self.Z = self.Z_full
        self.weights = np.ones(self.M)
        self.mapping = np.arange(self.M)
        self.reduction_info = {}
        self.records_norm = np.linalg.norm(self.Z, axis=1)

        self.centroids = None                    # tâm đã nhúng (đưa vào mạch)
        self.old_centroids = None
        self.centroids_z = None                  # tâm trong không gian z-score
        self.centroids_norm = None
        self.cluster_assignment = [0] * self.M

        self.max_qbits = 0
        self.n_circuits = 0
        self.ite = 0
        # chỉ tiêu theo vòng giống code gốc
        self.SSE_list, self.silhouette_list, self.similarity_list, self.nm_info_list = [], [], [], []
        self.times = []
        self.execution_time_hw = []
        # chỉ tiêu theo vòng bổ sung
        self.assign_acc_list, self.ceiling_list, self.sampling_err_list, self.regret_list = [], [], [], []
        self.shots_list, self.circuits_list, self.useful_list = [], [], []
        self.fallback, self.rounds_list, self.undecided = 0, [], 0
        self.recorder = None                     # nếu là list: lưu (job, counts) để đo TVD
        self.tvd_list = []

    def set_shots(self, M_working):
        """Luật shot của code gốc (QKmeans.__init__): q1:1 1024 mỗi mạch; q1:k min(K*1024, 500000);
        qM:k min(K*M1*1024, 500000) với M1 = conf['M1'] hoặc số bản ghi (hướng E: số bản ghi đã giảm)."""
        conf = self.conf
        self.M1 = min(conf['M1'] or M_working, M_working) if self.quantization == 3 else None
        if conf['shots'] is None:
            if self.quantization == 1:
                self.shots = self.base
            elif self.quantization == 2:
                self.shots = min(self.K * self.base, self.cap)
            else:
                self.shots = min(self.K * self.M1 * self.base, self.cap)
        else:
            self.shots = int(conf['shots'])

    # =========================================================================================
    # Mạch
    # =========================================================================================
    def make_layout(self, K_loaded, M_loaded=1):
        return Layout(self.quantization, self.X_dim, K_loaded, M_loaded, self.loader, self.esis)

    @property
    def X_dim(self):
        return self.X.shape[1]

    def _registers(self, layout):
        a = QuantumRegister(1, 'a')                                          # ancilla phân biệt nhánh
        i = QuantumRegister(layout.n_i, 'i') if layout.n_i else None         # chỉ số đặc trưng
        r = QuantumRegister(1, 'r') if layout.has_r else None                # nơi mã hoá giá trị (FF-QRAM)
        q = QuantumRegister(layout.n_anc, 'q') if layout.n_anc else None     # qubit phụ của mcry
        c = QuantumRegister(layout.n_c, 'c') if layout.n_c else None         # chỉ số tâm
        m = QuantumRegister(layout.n_m, 'qramindex') if layout.n_m else None # chỉ số bản ghi
        outcome = ClassicalRegister(layout.nbits, 'bit')
        regs = [x for x in (a, i, r, q, c, m) if x is not None]
        return a, i, r, q, c, m, QuantumCircuit(*regs, outcome), outcome

    def _measure(self, circuit, layout, a, r, c, m, outcome):
        if r is not None:
            circuit.measure(r, outcome[0])
        circuit.h(a)
        circuit.measure(a, outcome[layout.off_a])
        for b in range(layout.n_c):
            circuit.measure(c[b], outcome[layout.off_c + b])
        for b in range(layout.n_m):
            circuit.measure(m[b], outcome[layout.off_m + b])

    def _load_other(self, circuit, layout, a, i, r, c, m, records, centroids):
        """Bộ nạp của hướng C (ucry, amplitude, cap)."""
        R, C = cell_vectors(layout, records, centroids)
        if layout.loader == 'ucry':
            encode_ucry(circuit, layout, a, i, r, c, m, R, C)
        elif layout.loader == 'amplitude':
            encode_amplitude(circuit, layout, a, i, c, m, R, C)
        else:
            encode_cap(circuit, layout, a, i, c, m, R, C)

    def circuit_q1_1(self, layout, record, centroid):
        """Mạch q1:1 cho một cặp bản ghi–tâm (computing_cluster_1 của code gốc)."""
        a, i, r, q, c, m, circuit, outcome = self._registers(layout)
        circuit.h(a)
        if layout.has_r:
            prepare_index(circuit, i, layout.D, layout.esis_i)
        if layout.loader == 'ffqram':
            encodeVector(circuit, centroid, i, a[:] + i[:], r[0], q)     # (1) mã hoá TÂM
            circuit.x(a)
            encodeVector(circuit, record, i, a[:] + i[:], r[0], q)       # (2) mã hoá BẢN GHI
        else:
            self._load_other(circuit, layout, a, i, r, c, m, record[None, :], centroid[None, :])
        self._measure(circuit, layout, a, r, c, m, outcome)
        return circuit

    def circuit_q1_k(self, layout, record, centroids):
        """Mạch q1:k cho một bản ghi và mọi tâm (computing_cluster_2 của code gốc)."""
        a, i, r, q, c, m, circuit, outcome = self._registers(layout)
        circuit.h(a)
        if layout.has_r:
            prepare_index(circuit, i, layout.D, layout.esis_i)
        prepare_index(circuit, c, layout.K_loaded, layout.esis_c)
        if layout.loader == 'ffqram':
            encodeVector(circuit, record, i, a[:] + i[:], r[0], q)       # mã hoá bản ghi
            circuit.x(a)
            circuit.barrier()
            buildCentroidState(centroids, circuit, a, i, c, r, q)        # mã hoá K tâm
        else:
            self._load_other(circuit, layout, a, i, r, c, m, record[None, :], centroids)
        self._measure(circuit, layout, a, r, c, m, outcome)
        return circuit

    def circuit_qM_k(self, layout, records, centroids):
        """Mạch qM:k cho M1 bản ghi và mọi tâm (computing_cluster_3 của code gốc)."""
        a, i, r, q, c, m, circuit, outcome = self._registers(layout)
        circuit.h(a)
        if layout.has_r:
            prepare_index(circuit, i, layout.D, layout.esis_i)
        prepare_index(circuit, c, layout.K_loaded, layout.esis_c)
        prepare_index(circuit, m, layout.M_loaded, layout.esis_m)
        if layout.loader == 'ffqram':
            buildVectorsState(records, circuit, a, i, m, r, q)           # mã hoá M1 bản ghi
            circuit.x(a)
            circuit.barrier()
            buildCentroidState(centroids, circuit, a, i, c, r, q)        # mã hoá K tâm
        else:
            self._load_other(circuit, layout, a, i, r, c, m, records, centroids)
        self._measure(circuit, layout, a, r, c, m, outcome)
        return circuit

    def make_circuit(self, job):
        L = job['layout']
        if L.structure == 1:
            return self.circuit_q1_1(L, job['records'][0], job['centroids'][0])
        if L.structure == 2:
            return self.circuit_q1_k(L, job['records'][0], job['centroids'])
        return self.circuit_qM_k(L, job['records'], job['centroids'])

    # =========================================================================================
    # Bước gán cụm
    # =========================================================================================
    def _run_jobs(self, jobs, expected=False):
        if expected:
            return self.ideal.expected(jobs)
        counts = self.backend.run(jobs, self.make_circuit, self.rng)
        if self.recorder is not None:
            self.recorder.extend(zip(jobs, counts))
        if self.conf['record_tvd']:
            self.tvd_list += [measures.tvd(exact_probs(j['layout'], j['records'], j['centroids']), cnt)
                              for j, cnt in zip(jobs, counts)]
        if self.readout_mitigation:
            counts = [mitigate_readout(cnt, j['layout'].nbits, *self.backend.readout_error(j['layout']))
                      for cnt, j in zip(counts, jobs)]
        return counts

    def _jobs_fixed(self, X, MU, base=None):
        """Các mạch của một vòng theo luật shot của bài báo."""
        base = self.base if base is None else base
        M, K = len(X), len(MU)
        jobs, index = [], []
        if self.quantization == 1:
            L = self.make_layout(1, 1)
            shots = self.shots if base == self.base else base
            for v in range(M):
                for t in range(K):
                    jobs.append({'layout': L, 'records': X[v:v + 1], 'centroids': MU[t:t + 1], 'shots': shots})
                    index.append(([v], [t]))
        elif self.quantization == 2:
            L = self.make_layout(K, 1)
            shots = self.shots if base == self.base else min(K * base, self.cap)
            for v in range(M):
                jobs.append({'layout': L, 'records': X[v:v + 1], 'centroids': MU, 'shots': shots})
                index.append(([v], list(range(K))))
        else:
            M1 = min(self.M1, M)
            shots = self.shots if base == self.base else min(K * self.M1 * base, self.cap)
            for b in range(math.ceil(M / M1)):
                ids = list(range(b * M1, min(M, (b + 1) * M1)))
                jobs.append({'layout': self.make_layout(K, len(ids)), 'records': X[ids], 'centroids': MU,
                             'shots': shots})
                index.append((ids, list(range(K))))
        return jobs, index

    def _score(self, q, rn, cn):
        """Điểm tăng theo q, quyết định là argmin. Gốc: so q (tức khoảng cách trên mặt cầu);
        hướng A (và q1:1 với 2-norm như code gốc): khoảng cách Euclid trong không gian z-score."""
        if self.decoder == 'euclid' or (self.quantization == 1 and self.preprocessing == '2-norm'):
            return euclid_from_q(q, rn, cn, self.preprocessing)
        return np.asarray(q, dtype=float) + 0.0 * cn

    def assign_fixed(self, X, MU, rn, cn, expected=False, base=None):
        """Một bước gán với luật shot cố định. expected=True: số đếm ở shot vô hạn (trần)."""
        M, K = len(X), len(MU)
        jobs, index = self._jobs_fixed(X, MU, base)
        counts = self._run_jobs(jobs, expected)
        N0, N1 = np.zeros((M, K)), np.zeros((M, K))
        st = {'shots': int(sum(j['shots'] for j in jobs)), 'circuits': len(jobs), 'fallback': 0, 'rounds': 1}
        paper_cells = self.decoder == 'paper' and self.quantization != 1
        labels = np.zeros(M, dtype=int)
        for job, (rids, cids), cnt in zip(jobs, index, counts):
            n0, n1 = cell_counts(cnt, job['layout'])
            for v, rec in enumerate(rids):
                N0[rec, cids] = n0[v, :len(cids)]
                N1[rec, cids] = n1[v, :len(cids)]
                if paper_cells:
                    if self.quantization == 2:
                        # q1:k gốc: argmax số đếm a = 0 trên MỌI ô, kể cả ô đệm (QKmeans.py L300-305)
                        t = int(np.argmax(n0[v]))
                        if t >= len(cids):
                            st['fallback'] += 1
                            # FF-QRAM: ô đệm không có phép quay -> giữ luật gán cụm 0 của code gốc.
                            # amplitude/cap ghi |0...0> vào ô đệm -> bỏ qua ô đệm như mục 4.4 của bài.
                            t = 0 if job['layout'].has_r else int(np.argmax(n0[v, :len(cids)]))
                    else:
                        # qM:k gốc: ô có nghĩa có số đếm a = 0 lớn nhất; không có mẫu thì cụm 0 (L442-462).
                        # Code gốc sắp xếp (số đếm, khoá) tăng dần rồi lấy phần tử cuối: hoà thì chỉ số lớn thắng.
                        row = n0[v, :len(cids)]
                        t = len(row) - 1 - int(np.argmax(row[::-1])) if row.sum() > 0 else 0
                    labels[rec] = cids[t]
        st['useful'] = float((N0 + N1).sum())
        if not paper_cells:
            # q1:1 gốc: d = sqrt(4 - 4 n0/(n0+n1)) tăng theo q nên argmin d = argmin q; hướng A: Euclid
            S = self._score(q_hat(N0, N1), rn[:, None], cn[None, :])
            labels = np.argmin(S, axis=1)
        st['N0'], st['N1'] = N0, N1
        return labels, st

    def assign_adaptive(self, X, MU, rn, cn):
        """Hướng D: phân bổ shot thích ứng. Mỗi vòng nhân đôi số mẫu mục tiêu của các ô còn ứng viên;
        một tâm bị loại khi cận dưới điểm của nó lớn hơn cận trên nhỏ nhất; một bản ghi dừng khi còn
        một tâm, khi tâm tốt nhất tách hẳn, hoặc khi đã tiêu hết ngân sách shot của luật gốc
        (q1:1: 1024 mỗi cặp; q1:k: K*1024 mỗi bản ghi; qM:k: phần của bản ghi trong K*M1*1024).
        Nhờ chặn ngân sách, D không bao giờ tốn nhiều shot hơn luật gốc."""
        d = self.conf['D']
        M, K = len(X), len(MU)
        N0, N1 = np.zeros((M, K)), np.zeros((M, K))
        cand = [np.arange(K) for _ in range(M)]
        active = np.ones(M, dtype=bool)
        st = {'shots': 0, 'circuits': 0, 'fallback': 0, 'rounds': 0}

        def p_use(L):
            """Tỉ lệ shot kỳ vọng rơi vào một ô có nghĩa (và r = 1)."""
            pr = 1.0 / L.feature_slots if L.has_r else 1.0
            return pr * L.w_c()[0] * L.w_m()[0]

        # ngân sách shot của luật gốc
        if self.quantization == 1:
            L1 = self.make_layout(1, 1)
            budget = np.full((M, K), float(self.shots))            # theo cặp
            fixed = self.shots * p_use(L1)
        elif self.quantization == 2:
            budget = np.full(M, float(self.shots))                 # theo bản ghi
            fixed = self.shots * p_use(self.make_layout(K, 1))
        else:
            M1 = min(self.M1, M)
            budget = np.full(M, float(self.shots) / M1)            # phần của mỗi bản ghi
            fixed = self.shots * p_use(self.make_layout(K, M1))
        spent = np.zeros_like(budget)
        smax = d['max_samples']
        smax = float(d.get('budget_factor', 1.0)) * fixed if smax in (None, 'auto') else float(smax)
        target = d['start_samples']
        target = max(8.0, smax / 16.0) if target in (None, 'auto') else float(target)

        for _ in range(int(d['max_rounds'])):
            act = np.flatnonzero(active)
            if act.size == 0:
                break
            jobs, index = [], []
            if self.quantization == 1:
                L = self.make_layout(1, 1)
                for v in act:
                    for t in cand[v]:
                        need = target - (N0[v, t] + N1[v, t])
                        s = min(int(math.ceil(need / p_use(L))), int(budget[v, t] - spent[v, t])) if need > 0 else 0
                        if s > 0:
                            jobs.append({'layout': L, 'records': X[v:v + 1], 'centroids': MU[t:t + 1], 'shots': s})
                            index.append(([v], [int(t)]))
                            spent[v, t] += s
            elif self.quantization == 2:
                for v in act:
                    cj = cand[v]
                    L = self.make_layout(len(cj), 1)
                    need = target - (N0[v, cj] + N1[v, cj]).min()
                    s = min(int(math.ceil(need / p_use(L))), int(budget[v] - spent[v]), self.cap) if need > 0 else 0
                    if s > 0:
                        jobs.append({'layout': L, 'records': X[v:v + 1], 'centroids': MU[cj], 'shots': s})
                        index.append(([v], list(cj)))
                        spent[v] += s
            else:
                M1 = min(self.M1, M)
                for b in range(0, act.size, M1):
                    ids = list(act[b:b + M1])
                    L = self.make_layout(K, len(ids))
                    need = max(target - (N0[v, cand[v]] + N1[v, cand[v]]).min() for v in ids)
                    room = min(budget[v] - spent[v] for v in ids) * len(ids)
                    s = min(int(math.ceil(need / p_use(L))), int(room), self.cap) if need > 0 else 0
                    if s > 0:
                        jobs.append({'layout': L, 'records': X[ids], 'centroids': MU, 'shots': s})
                        index.append((ids, list(range(K))))
                        for v in ids:
                            spent[v] += s / len(ids)
            if not jobs:
                break
            counts = self._run_jobs(jobs)
            st['rounds'] += 1
            st['shots'] += int(sum(j['shots'] for j in jobs))
            st['circuits'] += len(jobs)
            for job, (rids, cids), cnt in zip(jobs, index, counts):
                n0, n1 = cell_counts(cnt, job['layout'])
                for v, rec in enumerate(rids):
                    N0[rec, cids] += n0[v, :len(cids)]
                    N1[rec, cids] += n1[v, :len(cids)]
            for v in act:
                cj = cand[v]
                n = N0[v, cj] + N1[v, cj]
                lo, hi = ci_bounds(N1[v, cj], n, d['ci'], float(d['z']), float(d['delta']))
                s = self._score(q_hat(N0[v, cj], N1[v, cj]), self._rn[v], self._cn[cj])
                slo, shi = self._score(lo, self._rn[v], self._cn[cj]), self._score(hi, self._rn[v], self._cn[cj])
                keep = slo <= shi.min()
                b = int(np.argmin(s))
                others = np.delete(np.arange(len(cj)), b)
                separated = others.size == 0 or shi[b] <= slo[others].min() + float(d['eps']) * abs(s[b])
                if keep.sum() >= 1:
                    cand[v] = cj[keep]
                left = (budget[v, cand[v]] - spent[v, cand[v]]).max() if self.quantization == 1 else budget[v] - spent[v]
                if len(cand[v]) == 1 or separated or (n >= smax).all() or left < 1:
                    active[v] = False
            target = min(target * float(d['growth']), smax)
        labels = np.empty(M, dtype=int)
        for v in range(M):
            cj = cand[v]
            s = self._score(q_hat(N0[v, cj], N1[v, cj]), self._rn[v], self._cn[cj])
            labels[v] = cj[int(np.argmin(s))]
        st['useful'] = float((N0 + N1).sum())
        st['undecided'] = int(active.sum())
        st['N0'], st['N1'] = N0, N1
        return labels, st

    def assignment(self):
        """Gán cụm cho mọi bản ghi với các tâm hiện tại (tương ứng computing_cluster_1/2/3 của code gốc)."""
        X, MU = self.X, self.centroids
        self._rn, self._cn = self.records_norm, self.centroids_norm
        if self.adaptive:
            labels, st = self.assign_adaptive(X, MU, self._rn, self._cn)
        else:
            labels, st = self.assign_fixed(X, MU, self._rn, self._cn)
        self.cluster_assignment = labels
        return st

    def Qk1_1(self):
        return self.assignment()

    def Qk1_k(self):
        return self.assignment()

    def QkM_k(self):
        return self.assignment()

    # =========================================================================================
    # Cập nhật tâm, luật dừng, vòng lặp
    # =========================================================================================
    def computing_centroids(self):
        """Tâm mới = trung bình (có trọng số với hướng E) của các bản ghi trong cụm, trong không gian
        z-score; cụm rỗng giữ tâm cũ. Sau đó nhúng lại và tính chuẩn đúng của tâm."""
        labels = np.asarray(self.cluster_assignment)
        C = self.centroids_z.copy()
        for k in range(self.K):
            sel = labels == k
            if sel.any():
                C[k] = np.average(self.Z[sel], axis=0, weights=self.weights[sel])
        self.centroids_z = C
        self.centroids = embed(C, self.preprocessing)
        self.centroids_norm = np.linalg.norm(C, axis=1)

    def stop_condition(self):
        if self.old_centroids is None:
            return False
        if np.linalg.norm(self.centroids - self.old_centroids, ord='fro') >= self.sc_tresh:
            return False
        return True

    def initial_centroids(self, seed=None):
        """Tâm khởi tạo như test.py của code gốc: k-means++ trên original_df (hoặc lấy ngẫu nhiên)."""
        seed = self.conf['seed'] if seed is None else seed
        if self.conf['random_init_centroids']:
            return self.dataset.original_df.sample(n=self.K, random_state=seed).values
        C0, _ = kmeans_plusplus(self.dataset.original_df.values, n_clusters=self.K, random_state=seed)
        return C0

    def prepare(self, initial_centroids, records=None):
        """Đặt dữ liệu làm việc và tâm ban đầu (z-score -> nhúng -> chuẩn) trước vòng lặp.
        records: chỉ số một tập con bản ghi (thí nghiệm một bước gán); không dùng chung với hướng E."""
        C0 = np.array(initial_centroids, dtype=float, copy=True)            # không sửa mảng của người gọi
        Z = self.Z_full if records is None else self.Z_full[np.asarray(records)]
        # hướng E: dữ liệu làm việc là dữ liệu đã giảm (mọi chỉ tiêu vẫn tính trên M bản ghi gốc)
        Ecf = self.conf['E']
        pca_dim = Ecf['pca_dim'].get(self.dataset_name, 2) if isinstance(Ecf['pca_dim'], dict) else int(Ecf['pca_dim'])
        self.Z, C0w, self.weights, self.mapping, self.reduction_info = reduce_data(
            Z, C0, self.reduction, pca_dim=pca_dim, codebook_size=int(Ecf['codebook_size']),
            seed=self.conf['seed'])
        self.X = embed(self.Z, self.preprocessing)
        self.records_norm = np.linalg.norm(self.Z, axis=1)
        self.centroids_z = C0w
        self.centroids = embed(C0w, self.preprocessing)
        self.centroids_norm = np.linalg.norm(C0w, axis=1)
        self.old_centroids = None
        self.cluster_assignment = [0] * len(self.Z)
        self.set_shots(len(self.Z))
        self.max_qbits = self.make_layout(self.K, self.M1 or 1).num_qubits

    def run(self, initial_centroids=None, seed=None):
        if initial_centroids is None:
            initial_centroids = self.initial_centroids(seed)
        self.prepare(initial_centroids)

        while not self.stop_condition():
            start = time.time()
            self.old_centroids = self.centroids.copy()
            C_used, MU_used = self.centroids_z.copy(), self.centroids.copy()
            if self.quantization == 1:
                st = self.Qk1_1()
            elif self.quantization == 2:
                st = self.Qk1_k()
            else:
                st = self.QkM_k()
            self._iteration_measures(st, C_used, MU_used)
            self.computing_centroids()
            self.similarity_list.append(self._sim_paper())
            labels_full = np.asarray(self.cluster_assignment)[self.mapping]
            self.SSE_list.append(self.SSE(labels_full))
            self.silhouette_list.append(self.silhouette(labels_full))
            self.nm_info_list.append(self.nm_info(labels_full))
            self.times.append(time.time() - start)
            self.ite = self.ite + 1
            if self.ite == self.max_iterations:
                break
        self.final_labels = np.asarray(self.cluster_assignment)[self.mapping]
        return self.final_labels

    # =========================================================================================
    # Chỉ tiêu
    # =========================================================================================
    def _iteration_measures(self, st, C_used, MU_used):
        w = self.weights / self.weights.sum()
        labels = np.asarray(self.cluster_assignment)
        d2 = measures.sq_dists(self.Z, C_used)
        exact = d2.argmin(axis=1)
        self.assign_acc_list.append(min(1.0, float(w[labels == exact].sum())))
        rows = np.arange(len(self.Z))
        best = (self.weights * d2[rows, exact]).sum()
        self.regret_list.append(float((self.weights * (d2[rows, labels] - d2[rows, exact])).sum() / max(best, 1e-12)))
        if self.conf['track_ceiling']:
            # trần = cùng luật quyết định ở shot vô hạn (chỉ còn sai lệch); lỗi lấy mẫu = tỉ lệ bản ghi
            # có nhãn khác quyết định ở shot vô hạn (chỉ còn nhiễu)
            lab_c, _ = self.assign_fixed(self.X, MU_used, self.records_norm, self.centroids_norm, expected=True)
            self.ceiling_list.append(min(1.0, float(w[lab_c == exact].sum())))
            self.sampling_err_list.append(float(w[labels != lab_c].sum()))
        self.shots_list.append(st['shots'])
        self.circuits_list.append(st['circuits'])
        self.useful_list.append(st['useful'])
        self.rounds_list.append(st.get('rounds', 1))
        self.fallback += st.get('fallback', 0)
        self.undecided += st.get('undecided', 0)
        self.n_circuits = st['circuits']

    def _sim_paper(self):
        """SIM của bài (measures.check_similarity): nhãn so với tâm gần nhất trong không gian đã nhúng,
        với tâm MỚI. Chỉ để đối chiếu với bảng của bài."""
        near = measures.sq_dists(self.X, self.centroids).argmin(axis=1)
        w = self.weights / self.weights.sum()
        return min(100.0, 100.0 * float(w[np.asarray(self.cluster_assignment) == near].sum()))

    def SSE(self, labels=None):
        labels = self.final_labels if labels is None else labels
        return round(measures.sse(self.Z_full, labels), 3)

    def silhouette(self, labels=None):
        labels = self.final_labels if labels is None else labels
        if len(set(labels)) <= 1:
            return None
        return round(metrics.silhouette_score(self.Z_full, labels, metric='euclidean'), 3)

    def vmeasure(self, labels=None):
        labels = self.final_labels if labels is None else labels
        if self.dataset.ground_truth is None:
            return None
        return round(metrics.v_measure_score(self.dataset.ground_truth, labels), 3)

    def nm_info(self, labels=None):
        labels = self.final_labels if labels is None else labels
        if self.dataset.ground_truth is None:
            return None
        return round(metrics.normalized_mutual_info_score(self.dataset.ground_truth, labels), 3)

    def avg_sim(self):
        return round(float(np.mean(self.similarity_list)), 2)

    def avg_ite_time(self):
        return round(float(np.mean(self.times)), 2)

    def summary(self, reference=None):
        """Mọi chỉ tiêu của lần chạy (một hàng của runs.csv). reference: k-Means hội tụ từ cùng tâm."""
        shots = int(np.sum(self.shots_list))
        row = {
            'iterations': self.ite, 'converged': bool(self.stop_condition()),
            'assign_acc_mean': float(np.mean(self.assign_acc_list)), 'assign_acc_first': self.assign_acc_list[0],
            'regret_mean': float(np.mean(self.regret_list)), 'sim_paper': float(np.mean(self.similarity_list)),
            'shots_total': shots, 'shots_per_iter': shots / max(self.ite, 1),
            'circuits_total': int(np.sum(self.circuits_list)),
            'circuits_per_iter': float(np.sum(self.circuits_list)) / max(self.ite, 1),
            'useful_fraction': float(np.sum(self.useful_list)) / shots if shots else np.nan,
            'fallback': self.fallback, 'rounds_mean': float(np.mean(self.rounds_list)),
            'undecided': self.undecided, 'max_qbits': self.max_qbits, 'M1': self.M1,
            'shots_per_circuit': self.shots,
        }
        if self.ceiling_list:
            row.update({'ceiling_first': self.ceiling_list[0], 'ceiling_mean': float(np.mean(self.ceiling_list)),
                        'sampling_err_mean': float(np.mean(self.sampling_err_list))})
        if self.tvd_list:
            row['tvd_mean'] = float(np.mean(self.tvd_list))
        for k, v in self.reduction_info.items():
            row['E_' + k] = v
        row.update(measures.final_metrics(self.Z_full, self.dataset.ground_truth, self.final_labels, reference))
        return row

    def iteration_rows(self):
        rows = []
        for t in range(self.ite):
            rows.append({'iter': t + 1, 'sse_iter': self.SSE_list[t], 'similarity': self.similarity_list[t],
                         'assign_acc': self.assign_acc_list[t],
                         'ceiling': self.ceiling_list[t] if self.ceiling_list else np.nan,
                         'shots_iter': self.shots_list[t], 'circuits_iter': self.circuits_list[t]})
        return rows

    def print_params(self):
        print("Parameters: VERSION = " + str(self.quantization) + ", pipeline = " + str(self.pipeline) +
              ", K = " + str(self.K) + ", M = " + str(self.M) + ", N = " + str(self.N) + ", M1 = " + str(self.M1) +
              ", shots = " + str(self.shots) + ", backend = " + self.backend.name)

    def print_result(self):
        print("Iterations: " + str(self.ite) + "/" + str(self.max_iterations))
        print("Average iteration time: " + str(self.avg_ite_time()) + " sec")
        print("Average similarity w.r.t classical assignment (SIM): " + str(self.avg_sim()) + "%")
        print("SSE: " + str(self.SSE()))
        print("Silhouette score: " + str(self.silhouette()))
        print("Vmeasure: " + str(self.vmeasure()))
        print("Normalized mutual info score: " + str(self.nm_info()))
        print("Shots: " + str(int(np.sum(self.shots_list))) + ", circuits: " + str(int(np.sum(self.circuits_list))))

    def save_measures(self, filename):
        pd.DataFrame({'similarity': self.similarity_list, 'SSE': self.SSE_list,
                      'silhouette': self.silhouette_list, 'nm_info': self.nm_info_list}).to_csv(filename)
