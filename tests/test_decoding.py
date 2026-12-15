"""Giải mã số đếm: luật của code gốc, hướng A, khử lỗi đọc, khoảng tin cậy, Holm."""
import numpy as np
import pytest

from QKmeans import QKmeans, ci_bounds, q_hat
from QRAM import Layout
from backend import apply_readout, cell_counts, counts_to_vector, mitigate_readout
from classical import kmeanspp
from dataset import Dataset, embed, euclid_from_q
from utility.measures import sq_dists
from utility.stats import holm


@pytest.fixture(scope='module')
def iris():
    ds = Dataset('iris', 'ISP')
    return ds, kmeanspp(ds.original_df.values, 3, 0)


# ---- luật giải mã của code gốc, viết lại trên dict số đếm của Qiskit (QKmeans.py gốc L300-305, L440-462) ----
def original_q1k(counts, C):
    good = {k: v for k, v in counts.items() if k.endswith('01')}
    cluster = int(max(good, key=good.get)[:C], 2)
    return 0 if cluster >= 3 else cluster


def original_qMk(counts, C, QI, M1, K=3):
    good = {k: v for k, v in counts.items() if k.endswith('01')}
    out = []
    for v in range(M1):
        strbin = ('{0:0' + str(QI) + 'b}').format(v)
        vi = {k: good[k] for k in good if k.startswith(strbin)}
        if not vi:
            out.append(0)
            continue
        srt = sorted((n, k) for k, n in vi.items())
        cluster = int(srt[-1][1][QI:-2], 2)
        ind = 2
        while cluster >= K and ind <= len(srt):
            cluster = int(srt[-ind][1][QI:-2], 2)
            ind += 1
        out.append(0 if cluster >= K else cluster)
    return out


def _random_counts(nbits, rng, total=4000):
    p = rng.dirichlet(np.ones(2 ** nbits) * 0.7)
    n = rng.multinomial(total, p)
    return {format(o, '0' + str(nbits) + 'b'): int(c) for o, c in enumerate(n) if c > 0}


class _FixedBackend:
    """Backend giả trả về đúng các dict số đếm đã chuẩn bị (để so luật giải mã)."""
    name = 'fixed'

    def __init__(self, dicts):
        self.dicts = dicts
        self.log = {'jobs': []}

    def run(self, jobs, builder, rng):
        return [counts_to_vector(d, j['layout'].nbits) for d, j in zip(self.dicts, jobs)]

    def readout_error(self, layout):
        return 0.0, 0.0


def test_q1k_decision_equals_original(iris):
    ds, C0 = iris
    rng = np.random.default_rng(3)
    qk = QKmeans(ds, {'quantization': 2, 'pipeline': 'original', 'track_ceiling': False})
    qk.prepare(C0, records=np.arange(20))
    L = qk.make_layout(3, 1)
    dicts = [_random_counts(L.nbits, rng) for _ in range(20)]
    qk.backend = _FixedBackend(dicts)
    labels, _ = qk.assign_fixed(qk.X, qk.centroids, qk.records_norm, qk.centroids_norm)
    assert list(labels) == [original_q1k(d, L.n_c) for d in dicts]


def test_qMk_decision_equals_original(iris):
    ds, C0 = iris
    rng = np.random.default_rng(5)
    qk = QKmeans(ds, {'quantization': 3, 'pipeline': 'original', 'M1': 6, 'track_ceiling': False})
    qk.prepare(C0, records=np.arange(6))
    L = qk.make_layout(3, 6)
    d = _random_counts(L.nbits, rng, total=300)       # ít shot: có ô thiếu mẫu, có hoà
    qk.backend = _FixedBackend([d])
    labels, _ = qk.assign_fixed(qk.X, qk.centroids, qk.records_norm, qk.centroids_norm)
    assert list(labels) == original_qMk(d, L.n_c, L.n_m, 6)


def test_q11_decision_equals_original_distance(iris):
    """q1:1 gốc: d = sqrt(4 - 4 n01/(n01+n11)), argmin; ở đây argmin q̂ (cùng thứ tự)."""
    n01, n11 = np.array([700., 500., 900.]), np.array([300., 500., 100.])
    d = np.sqrt(4 - 4 * n01 / (n01 + n11))
    assert np.argmin(d) == np.argmin(q_hat(n01, n11))


def test_cell_counts_bit_order():
    """bit 0 = r, bit 1 = a, rồi c, rồi qramindex (như code gốc)."""
    L = Layout(3, 4, 3, 5)
    key = '011' + '10' + '0' + '1'          # qramindex = 3, c = 2, a = 0, r = 1
    n0, n1 = cell_counts(counts_to_vector({key: 7}, L.nbits), L)
    assert n0[3, 2] == 7 and n0.sum() == 7 and n1.sum() == 0


@pytest.mark.parametrize('prep', ['ISP', '2-norm'])
def test_direction_A_recovers_euclid(iris, prep):
    ds, C = iris
    Z = ds.original_df.values
    X, MU = embed(Z, prep), embed(C, prep)
    q = ((X[:, None, :] - MU[None, :, :]) ** 2).sum(-1) / 4
    d2 = euclid_from_q(q, np.linalg.norm(Z, axis=1)[:, None], np.linalg.norm(C, axis=1)[None, :], prep)
    assert np.allclose(d2, sq_dists(Z, C), atol=1e-9)


@pytest.mark.parametrize('structure', [1, 2, 3])
def test_decision_rules_at_infinite_shots(iris, structure):
    """Ở shot vô hạn, hướng A gán đúng tuyệt đối; luật của bài dừng dưới 100% vì ISP không bảo toàn khoảng cách."""
    ds, C = iris
    Z = ds.original_df.values
    exact = sq_dists(Z, C).argmin(axis=1)
    for tok, check in (('A', lambda a: a == 1.0), ('original', lambda a: 0.8 < a < 1.0)):
        qk = QKmeans(ds, {'quantization': structure, 'pipeline': tok})
        qk.prepare(C)
        lab, _ = qk.assign_fixed(qk.X, qk.centroids, qk.records_norm, qk.centroids_norm, expected=True)
        assert check((lab == exact).mean()), (tok, (lab == exact).mean())


def test_readout_mitigation_inverts_the_channel():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(16))
    noisy = apply_readout(P, 4, 0.03, 0.05)
    back = mitigate_readout(noisy * 1e6, 4, 0.03, 0.05) / 1e6
    assert np.allclose(back, P, atol=1e-9)


def test_ci_and_holm():
    for method in ('wilson', 'cp', 'hoeffding'):
        lo, hi = ci_bounds(np.array([30]), np.array([100]), method, 3.0, 0.01)
        assert lo[0] < 0.3 < hi[0]
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
