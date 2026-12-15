"""Mạch: (1) mạch 'original' trùng mạch của code gốc; (2) mọi mạch cho đúng phân bố của backend exact;
(3) số qubit của Bảng 6 trong bài."""
import importlib.util
import itertools
import math
import os

import numpy as np
import pandas as pd
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

from QKmeans import QKmeans
from QRAM import Layout
from backend import exact_probs
from classical import kmeanspp
from dataset import Dataset, embed

# Đường dẫn tới bản clone của repo gốc (https://github.com/AlessandroPoggiali/QKmeans); không có thì bỏ qua phép so.
ORIGINAL_CANDIDATES = [os.environ.get('QKMEANS_ORIGINAL', ''), '../QKmeans-original', '../QKmeans_original',
                       '../alessandropoggiali/qkmeans', '../../alessandropoggiali/qkmeans']


def _original_qram():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in ORIGINAL_CANDIDATES:
        if not c:
            continue
        p = c if os.path.isabs(c) else os.path.normpath(os.path.join(here, '..', c))
        f = os.path.join(p, 'QRAM.py')
        if os.path.exists(f) and os.path.exists(os.path.join(p, 'QKmeans.py')):
            spec = importlib.util.spec_from_file_location('orig_QRAM', f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


ORIG = _original_qram()


@pytest.fixture(scope='module')
def iris():
    ds = Dataset('iris', 'ISP')
    return ds, kmeanspp(ds.original_df.values, 3, 7)


def measured_probs(circ, layout):
    """Xác suất trên các qubit được đo, theo thứ tự bit cổ điển (bit 0 = r nếu có, rồi a, c, qramindex)."""
    c2 = circ.remove_final_measurements(inplace=False)
    reg = {r.name: r for r in c2.qregs}
    qs = ([reg['r'][0]] if layout.has_r else []) + [reg['a'][0]] + (list(reg['c']) if 'c' in reg else []) \
        + (list(reg['qramindex']) if 'qramindex' in reg else [])
    return Statevector(c2).probabilities([c2.find_bit(q).index for q in qs])


def _qk(ds, structure, pipeline, M1=None):
    qk = QKmeans(ds, {'quantization': structure, 'pipeline': pipeline, 'M1': M1})
    return qk


def _job(qk, structure, X, MU, rec_idx, cen_idx):
    rec, cen = X[rec_idx], MU[cen_idx]
    return {'layout': qk.make_layout(len(cen), len(rec)), 'records': rec, 'centroids': cen, 'shots': 1}


# ---------------------------------------------------------------------------------------------
# (1) mạch 'original' = mạch của code gốc (QKmeans.py computing_cluster_1/2/3 + QRAM.py)
# ---------------------------------------------------------------------------------------------
def _original_circuit(structure, records, centroids, N, K):
    """Dựng mạch đúng như code gốc (thanh ghi a, i, r, q, c, qramindex; mcry chế độ mặc định của Qiskit)."""
    I = math.ceil(math.log(N, 2))
    C = 1 if K == 1 else math.ceil(math.log(K, 2))
    a, i, r = QuantumRegister(1, 'a'), QuantumRegister(I, 'i'), QuantumRegister(1, 'r')
    if structure == 1:
        A = I + 1 - 2
        q = QuantumRegister(A, 'q') if A > 0 else None
        circ = QuantumCircuit(*[x for x in (a, i, r, q) if x is not None])
        circ.h(a)
        circ.h(i)
        ORIG.encodeVector(circ, centroids[0], i, a[:] + i[:], r[0], q)
        circ.x(a)
        ORIG.encodeVector(circ, records[0], i, a[:] + i[:], r[0], q)
        circ.h(a)
        return circ
    c = QuantumRegister(C, 'c')
    if structure == 2:
        A = I + C + 1 - 2
        q = QuantumRegister(A, 'q') if A > 0 else None
        circ = QuantumCircuit(*[x for x in (a, i, r, q, c) if x is not None])
        circ.h(a)
        circ.h(i)
        circ.h(c)
        ORIG.encodeVector(circ, records[0], i, a[:] + i[:], r[0], q)
        circ.x(a)
        ORIG.buildCentroidState(centroids, circ, a, i, c, r, q)
        circ.h(a)
        return circ
    M1 = len(records)
    QI = max(1, math.ceil(math.log(M1, 2)))
    A = I + C + QI + 1 - 2 - min(C, QI)
    q = QuantumRegister(A, 'q') if A > 0 else None
    m = QuantumRegister(QI, 'qramindex')
    circ = QuantumCircuit(*[x for x in (a, i, r, q, c, m) if x is not None])
    circ.h(a)
    circ.h(i)
    circ.h(c)
    circ.h(m)
    ORIG.buildVectorsState(pd.DataFrame(records), circ, a, i, m, r, q)
    circ.x(a)
    ORIG.buildCentroidState(centroids, circ, a, i, c, r, q)
    circ.h(a)
    return circ


def _orig_probs(circ, has_c, has_m):
    reg = {r.name: r for r in circ.qregs}
    qs = [reg['r'][0], reg['a'][0]] + (list(reg['c']) if has_c else []) + (list(reg['qramindex']) if has_m else [])
    return Statevector(circ).probabilities([circ.find_bit(q).index for q in qs])


@pytest.mark.skipif(ORIG is None, reason='không tìm thấy bản clone repo gốc (đặt biến QKMEANS_ORIGINAL)')
@pytest.mark.parametrize('structure', [1, 2, 3])
def test_original_circuit_equals_paper_code(iris, structure):
    ds, C0 = iris
    X, MU = embed(ds.original_df.values), embed(C0)
    qk = _qk(ds, structure, 'original')
    qk.prepare(C0)
    if structure == 1:
        rec_idx, cen_idx = [10], [1]
    elif structure == 2:
        rec_idx, cen_idx = [60], [0, 1, 2]
    else:
        rec_idx, cen_idx = [3, 70, 120, 40, 99], [0, 1, 2]
    job = _job(qk, structure, X, MU, rec_idx, cen_idx)
    mine = measured_probs(qk.make_circuit(job), job['layout'])
    orig = _orig_probs(_original_circuit(structure, X[rec_idx], MU[cen_idx], X.shape[1], 3), structure > 1, structure == 3)
    assert mine.shape == orig.shape
    assert np.max(np.abs(mine - orig)) < 1e-9
    # cùng số qubit với code gốc (max_qbits)
    assert qk.make_circuit(job).num_qubits == _original_circuit(structure, X[rec_idx], MU[cen_idx], X.shape[1], 3).num_qubits


# ---------------------------------------------------------------------------------------------
# (2) mọi mạch = phân bố đóng của backend exact
# ---------------------------------------------------------------------------------------------
CASES = list(itertools.product([1, 2, 3], ['original', 'C:ucry', 'C', 'C:cap'], [False, True], ['ISP', '2-norm']))


@pytest.mark.parametrize('structure,loader,esis,prep', CASES)
def test_circuit_matches_exact_model(structure, loader, esis, prep):
    ds = Dataset('iris', prep)
    C0 = kmeanspp(ds.original_df.values, 3, 7)
    X, MU = embed(ds.original_df.values, prep), embed(C0, prep)
    pipe = loader if not esis else ('B' if loader == 'original' else 'B+' + loader)
    qk = QKmeans(ds, {'quantization': structure, 'pipeline': pipe, 'M1': 5})
    qk.prepare(C0)
    if structure == 1:
        rec_idx, cen_idx = [10], [1]
    elif structure == 2:
        rec_idx, cen_idx = [60], [0, 1, 2]
    else:
        rec_idx, cen_idx = [3, 70, 120, 40, 99], [0, 1, 2]
    job = _job(qk, structure, X, MU, rec_idx, cen_idx)
    circ = qk.make_circuit(job)
    p_circ = measured_probs(circ, job['layout'])
    p_model = exact_probs(job['layout'], job['records'], job['centroids'])
    assert p_circ.shape == p_model.shape
    assert np.max(np.abs(p_circ - p_model)) < 1e-9
    assert circ.num_qubits == job['layout'].num_qubits


def test_wine_q1k_all_loaders():
    ds = Dataset('wine', 'ISP')
    C0 = kmeanspp(ds.original_df.values, 3, 1)
    X, MU = embed(ds.original_df.values), embed(C0)
    for pipe in ['original', 'C:ucry', 'C', 'C:cap', 'B+C']:
        qk = QKmeans(ds, {'quantization': 2, 'pipeline': pipe})
        qk.prepare(C0)
        job = _job(qk, 2, X, MU, [0], [0, 1, 2])
        p = measured_probs(qk.make_circuit(job), job['layout'])
        assert np.max(np.abs(p - exact_probs(job['layout'], job['records'], job['centroids']))) < 1e-9


# ---------------------------------------------------------------------------------------------
# (3) Bảng 6 của bài: IRIS, K = 3, ISP -> 5 / 9 / 23 qubit (qM:k với M1 = M = 150)
# ---------------------------------------------------------------------------------------------
def test_paper_table6_qubits():
    assert Layout(1, 4, 1, 1).num_qubits == 5
    assert Layout(2, 4, 3, 1).num_qubits == 9
    assert Layout(3, 4, 3, 150).num_qubits == 23
