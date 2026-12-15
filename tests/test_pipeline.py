"""Chạy trọn: mọi token pipeline ở cả ba cấu trúc, các mốc cổ điển, luật shot, thí nghiệm và báo cáo."""
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

import config
from QKmeans import QKmeans
from classical import Kmeans, reference
from dataset import Dataset
from experiments import run_experiment, run_one

TOKENS = ['original', 'A', 'B', 'C', 'C:ucry', 'C:cap', 'D', 'E', 'E:pca', 'E:pca,codebook', 'RM', 'A+D',
          'A+B+C+D', 'A+B+C+RM']


@pytest.fixture(scope='module')
def iris():
    ds = Dataset('iris', 'ISP')
    return ds, reference(ds, 3, 123)


def test_dataset_like_original():
    ds = Dataset('iris', 'ISP')
    assert ds.M == 150 and ds.N == 4 and list(ds.original_df.columns) == ['f0', 'f1', 'f2']
    assert np.allclose(np.linalg.norm(ds.df.values, axis=1), 1.0)
    w = Dataset('wine', 'ISP')
    assert w.M == 178 and w.N == 8


def test_kmeans_baseline_is_test_py(iris):
    """k-Means truyền thống = KMeans(n_init=1, max_iter=5, init=C0, tol=1e-4) của test.py; IRIS SSE ≈ 63.21."""
    ds, ref = iris
    km = Kmeans(ds, {'K': 3, 'max_iterations': 5, 'sc_tresh': 1e-4})
    labels = km.run(ref['C0'])
    sk = KMeans(n_clusters=3, n_init=1, max_iter=5, init=ref['C0'], tol=1e-4).fit(ds.original_df)
    assert np.array_equal(labels, sk.labels_)
    assert abs(km.summary(ref)['sse'] - 63.21) < 0.01


def test_paper_shot_rule(iris):
    ds, ref = iris
    shots = {q: QKmeans(ds, {'quantization': q}).shots for q in (1, 2, 3)}
    assert shots == {1: 1024, 2: 3072, 3: 460800}
    assert QKmeans(Dataset('wine', 'ISP'), {'quantization': 3}).shots == 500000      # chặn 500.000


@pytest.mark.parametrize('structure', [1, 2, 3])
def test_every_pipeline_runs(iris, structure):
    ds, ref = iris
    rows = {}
    for tok in TOKENS:
        qk = QKmeans(ds, {'quantization': structure, 'pipeline': tok, 'max_iterations': 2, 'M1': 8,
                          'noise': {'readout': 0.01}})
        qk.run(ref['C0'])
        s = qk.summary(ref)
        assert np.isfinite(s['sse_ratio']) and 1 <= s['iterations'] <= 2 and len(qk.iteration_rows()) == s['iterations']
        rows[tok] = s
    assert rows['A']['ceiling_first'] == 1.0
    assert rows['original']['ceiling_first'] < 1.0
    assert rows['C']['useful_fraction'] > rows['original']['useful_fraction']      # không hậu chọn r
    assert rows['E']['shots_total'] < rows['original']['shots_total']             # ít bản ghi hơn


@pytest.mark.parametrize('structure', [1, 2, 3])
def test_adaptive_never_exceeds_paper_budget(iris, structure):
    """Hướng D có chặn ngân sách: mỗi vòng không tốn nhiều shot hơn luật của bài, ở mọi mức shot."""
    ds, ref = iris
    for base in (64, 256, 1024):
        o = QKmeans(ds, {'quantization': structure, 'pipeline': 'original', 'shots_base': base, 'max_iterations': 2,
                         'M1': 16, 'track_ceiling': False})
        o.run(ref['C0'])
        d = QKmeans(ds, {'quantization': structure, 'pipeline': 'D', 'shots_base': base, 'max_iterations': 2,
                         'M1': 16, 'track_ceiling': False})
        d.run(ref['C0'])
        assert max(d.shots_list) <= o.shots_list[0], (base, d.shots_list, o.shots_list)


def test_run_one_and_report(tmp_path):
    row, iters = run_one({**config.PAPER_CONF, 'quantization': 2, 'pipeline': 'A', 'max_iterations': 2})
    assert row['structure'] == 'q1:k' and row['pipeline'] == 'A' and len(iters) == row['iterations']
    exp = {'type': 'grid', 'name': 'thử', 'params': {**{k: [v] for k, v in config.PAPER_CONF.items()},
                                                     'dataset_name': ['iris'], 'quantization': [1, 3],
                                                     'pipeline': ['kmeans', 'original', 'A', 'C'],
                                                     'seed': [123, 124, 125], 'max_iterations': [2], 'M1': [32]}}
    out = run_experiment(exp, out_dir=str(tmp_path / 'r'), n_processes=1, log=lambda *a: None)
    runs = pd.read_csv(os.path.join(out, 'runs.csv'))
    assert len(runs) == 2 * 4 * 3                          # k-Means nhân bản sang hai cấu trúc
    for f in ('report.html', 'tables/compare.csv', 'tables/scorecard.csv', 'figures/strip_sse_ratio.png'):
        assert os.path.exists(os.path.join(out, f)), f
