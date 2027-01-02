"""Nạp dữ liệu vào mạch.

Phần đầu giữ đúng các hàm của QRAM.py trong code gốc (FF-QRAM: mỗi giá trị một phép RY nhiều điều
khiển lên qubit r, chọn chỉ số bằng cổng X). Phần sau là các bộ nạp của hướng C và phép chồng chập
đều của hướng B, cùng lớp Layout mô tả bố cục thanh ghi để giải mã số đếm.

Thanh ghi (cùng tên với code gốc):
    a          qubit phụ của phép giao thoa (1 qubit)
    i          chỉ số đặc trưng (ceil(log2 N) qubit)
    r          qubit mã hoá giá trị của FF-QRAM (chỉ có ở bộ nạp ffqram, ucry)
    q          qubit phụ cho mcry chế độ 'basic' (chỉ có ở ffqram)
    c          chỉ số tâm (q1:k, qM:k)
    qramindex  chỉ số bản ghi (qM:k)

Thứ tự bit đo giống code gốc: bit 0 = r (nếu có), rồi a, rồi các bit c, rồi các bit qramindex.
"""
import math

import numpy as np
from qiskit.circuit.library import DiagonalGate, UCRYGate
from qiskit.circuit.library.data_preparation import UniformSuperpositionGate      # Qiskit < 2.4 chưa đưa ra ngoài

# =============================================================================================
# 1. Các hàm của code gốc (FF-QRAM)
# =============================================================================================
def indexing(circuit, Qregister, index):
    """Đặt cổng X lên các qubit có bit 0 của 'index' để điều khiển toàn-1 chọn đúng chỉ số."""
    size = Qregister.size
    xored = index ^ (pow(2, size) - 1)
    j = 1
    for k in (2 ** p for p in range(0, size)):
        if xored & k >= j:
            circuit.x(Qregister[j - 1])
        j = j + 1


def mcry(circuit, theta, controls, target, ancillas):
    """RY nhiều điều khiển như code gốc. Qiskit cũ mặc định chế độ 'basic' (dùng n-2 qubit phụ);
    Qiskit 2.x tự chọn chế độ khác, nên ở đây ghi rõ 'basic' để mạch giống bài báo (Bảng 6)."""
    controls = list(controls)
    need = len(controls) - 2
    if len(controls) == 1:
        circuit.cry(theta, controls[0], target)
    elif need > 0 and ancillas is not None:
        circuit.mcry(theta, controls, target, list(ancillas)[:need], mode='basic')
    else:
        circuit.mcry(theta, controls, target, mode='noancilla')


def encodeVector(circuit, data, i, controls, rotationQubits, ancillaQubits):
    for j in range(len(data)):
        indexing(circuit, i, j)                                   # chọn chỉ số đặc trưng j
        mcry(circuit, 2 * np.arcsin(np.clip(data[j], -1, 1)), controls, rotationQubits, ancillaQubits)
        indexing(circuit, i, j)                                   # trả lại các cổng X
        circuit.barrier()


def encodeCentroids(circuit, data, i, controls, rotationQubit, ancillaQubits, c, cluster):
    indexing(circuit, c, cluster)                                 # chọn ô tâm 'cluster'
    encodeVector(circuit, data, i, controls, rotationQubit, ancillaQubits)
    indexing(circuit, c, cluster)
    circuit.barrier()


def encodeVectors(circuit, data, i, controls, rotationQubit, ancillaQubits, qramindex, j):
    indexing(circuit, qramindex, j)                               # chọn ô bản ghi j
    encodeVector(circuit, data, i, controls, rotationQubit, ancillaQubits)
    indexing(circuit, qramindex, j)
    circuit.barrier()


def buildVectorsState(vectors, circuit, a, i, qramindex, r, q):
    for j in range(len(vectors)):
        encodeVectors(circuit, vectors[j], i, a[:] + i[:] + qramindex[:], r[0], q, qramindex, j)


def buildCentroidState(centroids, circuit, a, i, c, r, q):
    for cluster, centroid_vector in enumerate(centroids):
        encodeCentroids(circuit, centroid_vector, i, a[:] + i[:] + c[:], r[0], q, c, cluster)


# =============================================================================================
# 2. Bố cục thanh ghi (dùng chung cho dựng mạch, backend exact và giải mã)
# =============================================================================================
def clog2(n):
    return int(math.ceil(math.log2(n))) if n > 1 else 0


class Layout:
    """Bố cục thanh ghi của một mạch.

    structure : 1 (q1:1), 2 (q1:k), 3 (qM:k) như conf['quantization']
    D         : độ dài vecto đã nhúng (N của bài)
    K_loaded  : số tâm nạp trong mạch,  M_loaded: số bản ghi nạp trong mạch
    loader    : 'ffqram' | 'ucry' | 'amplitude' | 'cap'
    esis      : tập thanh ghi dùng chồng chập đều đúng số trạng thái (hướng B), ví dụ {'c','m','i'}
    """

    def __init__(self, structure, D, K_loaded, M_loaded, loader='ffqram', esis=()):
        self.structure, self.D, self.K_loaded, self.M_loaded = structure, D, K_loaded, M_loaded
        self.loader = loader
        self.has_r = loader in ('ffqram', 'ucry')
        self.esis_c = 'c' in esis
        self.esis_m = 'm' in esis
        self.esis_i = 'i' in esis and self.has_r          # chỉ FF-QRAM/ucry đặt i trong chồng chập
        self.n_i = clog2(math.ceil(D / 2)) if loader == 'cap' else max(1, clog2(D))
        if structure == 1:
            self.n_c = 0
        else:
            self.n_c = clog2(K_loaded) if self.esis_c else max(1, clog2(K_loaded))
        if structure == 3:
            self.n_m = clog2(M_loaded) if self.esis_m else max(1, clog2(M_loaded))
        else:
            self.n_m = 0
        # qubit phụ của mcry 'basic' = (số điều khiển lớn nhất) - 2, như Aqram_qbits của code gốc
        self.n_anc = 0
        if loader == 'ffqram':
            self.n_anc = max(0, max(1 + self.n_i + self.n_m, 1 + self.n_i + self.n_c) - 2)

    # vị trí các bit đo: r (nếu có), a, c..., qramindex...
    @property
    def off_a(self):
        return 1 if self.has_r else 0

    @property
    def off_c(self):
        return self.off_a + 1

    @property
    def off_m(self):
        return self.off_c + self.n_c

    @property
    def nbits(self):
        return self.off_m + self.n_m

    @property
    def num_qubits(self):
        return 1 + self.n_i + int(self.has_r) + self.n_anc + self.n_c + self.n_m

    @property
    def width(self):
        """Số chiều thực của vecto viết trên thanh ghi i (cap ghép 2 số thực thành 1 số phức)."""
        return 2 ** (self.n_i + 1) if self.loader == 'cap' else 2 ** self.n_i

    @property
    def feature_slots(self):
        """Số chỉ số đặc trưng trong chồng chập của FF-QRAM/ucry (Hadamard: 2^n_i, hướng B: đúng D)."""
        return self.D if self.esis_i else 2 ** self.n_i

    def w_c(self):
        return _weights(self.n_c, self.K_loaded, self.esis_c)

    def w_m(self):
        return _weights(self.n_m, self.M_loaded, self.esis_m)

    def key(self):
        return (self.structure, self.D, self.K_loaded, self.M_loaded, self.loader, self.esis_c, self.esis_m, self.esis_i)

    def __hash__(self):
        return hash(self.key())

    def __eq__(self, other):
        return isinstance(other, Layout) and self.key() == other.key()


def _weights(n_qubits, n_states, esis):
    """Trọng số của mỗi ô chỉ số: Hadamard chia đều 2^n ô, chồng chập đều (B) chỉ chia cho n_states ô thật."""
    size = 2 ** n_qubits
    if esis:
        w = np.zeros(size)
        w[:n_states] = 1.0 / n_states
        return w
    return np.full(size, 1.0 / size)


def cell_vectors(layout, records, centroids):
    """Vecto được viết vào từng ô chỉ số (đệm 0 tới width). Ô trống của FF-QRAM/ucry không có phép quay
    (r giữ |0>); ô trống của amplitude/cap là |0...0>."""
    W = layout.width
    R = np.zeros((2 ** layout.n_m, W))
    C = np.zeros((2 ** layout.n_c, W))
    R[:len(records), :records.shape[1]] = records
    C[:len(centroids), :centroids.shape[1]] = centroids
    if not layout.has_r:
        R[len(records):, 0] = 1.0
        C[len(centroids):, 0] = 1.0
    return R, C


# =============================================================================================
# 3. Hướng B: chồng chập đều đúng số trạng thái (Shukla & Vedula 2024, UniformSuperpositionGate)
# =============================================================================================
def prepare_index(circuit, register, n_states, esis):
    """Gốc: Hadamard lên cả thanh ghi (2^n ô, có ô đệm). Hướng B: chồng chập đều đúng n_states ô."""
    if register is None or len(register) == 0:
        return
    if esis and 1 < n_states < 2 ** len(register):
        circuit.append(UniformSuperpositionGate(n_states, len(register)), list(register))
    elif not esis or n_states > 1:
        circuit.h(register)


# =============================================================================================
# 4. Hướng C: các bộ nạp thay cho chuỗi mcry của FF-QRAM
# =============================================================================================
def encode_ucry(circuit, layout, a, i, r, c, m, R, C):
    """C:ucry — cùng trạng thái lượng tử với FF-QRAM nhưng viết bằng RY điều khiển đều (UCRY):
    không cần qubit phụ q, ít CX hơn nhiều; vẫn còn qubit r và phép hậu chọn r = 1."""
    F = 2 ** layout.n_i
    thR = 2 * np.arcsin(np.clip(R[:, :F], -1, 1))
    thC = 2 * np.arcsin(np.clip(C[:, :F], -1, 1))
    if layout.structure != 3:
        tab = np.zeros((C.shape[0], F, 2))               # (ô tâm t, đặc trưng s, a)
        tab[:, :, 1] = thR[0][None, :]                   # a = 1: bản ghi
        tab[:, :, 0] = thC                               # a = 0: tâm t
        ctrl = [a[0]] + list(i) + (list(c) if c is not None else [])
        circuit.append(UCRYGate(list(tab.reshape(-1))), [r[0]] + ctrl)
        return
    tr = np.zeros((R.shape[0], F, 2))
    tr[:, :, 1] = thR
    circuit.append(UCRYGate(list(tr.reshape(-1))), [r[0], a[0]] + list(i) + list(m))
    tc = np.zeros((C.shape[0], F, 2))
    tc[:, :, 0] = thC
    circuit.append(UCRYGate(list(tc.reshape(-1))), [r[0], a[0]] + list(i) + list(c))


def _tree_angles(V, signed_last=True):
    """Góc của cây RY (Möttönen) cho từng hàng của V (độ dài 2^n): mức l tác động lên qubit
    quan trọng thứ l; trả về danh sách mảng kích thước (số hàng, 2^l)."""
    rows, F = V.shape
    n = clog2(F)
    out = []
    for l in range(n):
        bs = F >> l
        half = bs // 2
        blk = V.reshape(rows, 2 ** l, bs)
        lo, hi = blk[..., :half], blk[..., half:]
        if half == 1 and signed_last:
            th = 2.0 * np.arctan2(hi[..., 0], lo[..., 0])
        else:
            th = 2.0 * np.arctan2(np.linalg.norm(hi, axis=-1), np.linalg.norm(lo, axis=-1))
        out.append(th)
    return out


def _branch_tables(layout, R, C, per_level):
    """Bảng góc theo (tiền tố, ô, a). q1:1 và q1:k gộp một khối điều khiển [a] + c
    (a = 1: bản ghi, a = 0: tâm t); qM:k có một khối bản ghi (điều khiển m) và một khối tâm (điều khiển c)."""
    if layout.structure != 3:
        tabs = []
        for lr, lc in zip(per_level(R), per_level(C)):
            tab = np.zeros((lr.shape[1], lc.shape[0], 2))
            tab[:, :, 1] = lr[0][:, None]
            tab[:, :, 0] = lc.T
            tabs.append(tab)
        return [('c', tabs)]
    rec_tabs, cen_tabs = [], []
    for lr, lc in zip(per_level(R), per_level(C)):
        tr = np.zeros((lr.shape[1], lr.shape[0], 2))
        tr[:, :, 1] = lr.T
        tc = np.zeros((lc.shape[1], lc.shape[0], 2))
        tc[:, :, 0] = lc.T
        rec_tabs.append(tr)
        cen_tabs.append(tc)
    return [('m', rec_tabs), ('c', cen_tabs)]


def _apply_tree(circuit, a, i, idx_reg, tabs):
    n = len(tabs)
    for l, tab in enumerate(tabs):
        target = i[n - 1 - l]
        prefix = [i[n - l + b] for b in range(l)]
        ctrl = [a[0]] + (list(idx_reg) if idx_reg is not None else []) + prefix
        circuit.append(UCRYGate(list(tab.reshape(-1))), [target] + ctrl)


def encode_amplitude(circuit, layout, a, i, c, m, R, C):
    """C (= C:amplitude) — nạp biên độ tất định bằng cây RY điều khiển đều trên thanh ghi i:
    không có qubit r, không cần hậu chọn, không cần qubit phụ."""
    for kind, tabs in _branch_tables(layout, R, C, _tree_angles):
        _apply_tree(circuit, a, i, m if kind == 'm' else c, tabs)


def encode_cap(circuit, layout, a, i, c, m, R, C):
    """C:cap — đóng gói biên độ phức: hai đặc trưng thực thành một biên độ phức (bớt 1 qubit i);
    độ lớn bằng cây RY, pha bằng một cổng chéo (DiagonalGate)."""
    zR = R[:, 0::2] + 1j * R[:, 1::2]
    zC = C[:, 0::2] + 1j * C[:, 1::2]
    if layout.n_i > 0:
        def per_level(V):
            return _tree_angles(V, signed_last=False)
        for kind, tabs in _branch_tables(layout, np.abs(zR), np.abs(zC), per_level):
            _apply_tree(circuit, a, i, m if kind == 'm' else c, tabs)
    phR, phC = np.angle(zR), np.angle(zC)
    ilist = list(i) if i is not None else []
    if layout.structure != 3:
        tab = np.zeros((phR.shape[1], phC.shape[0], 2))
        tab[:, :, 1] = phR[0][:, None]
        tab[:, :, 0] = phC.T
        circuit.append(DiagonalGate(list(np.exp(1j * tab.reshape(-1)))),
                       [a[0]] + (list(c) if c is not None else []) + ilist)
        return
    tr = np.zeros((phR.shape[1], phR.shape[0], 2))
    tr[:, :, 1] = phR.T
    circuit.append(DiagonalGate(list(np.exp(1j * tr.reshape(-1)))), [a[0]] + list(m) + ilist)
    tc = np.zeros((phC.shape[1], phC.shape[0], 2))
    tc[:, :, 0] = phC.T
    circuit.append(DiagonalGate(list(np.exp(1j * tc.reshape(-1)))), [a[0]] + list(c) + ilist)
