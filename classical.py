"""Phần cổ điển dùng chung và các mốc so sánh cổ điển.

    kmeanspp   tâm khởi tạo k-means++ trên original_df (như test.py của code gốc), dùng chung cho mọi pipeline
    reference  k-Means hội tụ hẳn (Lloyd tới khi nhãn không đổi) từ cùng tâm: mốc của sse_ratio, ari_km
    Kmeans     k-Means truyền thống đúng như kmeans_test trong test.py của code gốc:
               KMeans(n_clusters=K, n_init=1, max_iter=max_iterations, init=C0, tol=sc_tresh) trên original_df
    DeltaKmeans δ-k-Means của bài (Algorithm 1, deltakmeans.py): chọn ngẫu nhiên đều trong các tâm có
               bình phương khoảng cách cách tâm gần nhất không quá δ
"""
import time
import warnings

import numpy as np
from sklearn.cluster import KMeans, kmeans_plusplus

from utility import measures


def kmeanspp(Z, K, seed):
    C0, _ = kmeans_plusplus(np.asarray(Z, dtype=float), n_clusters=K, random_state=seed)
    return C0


def lloyd(Z, C0, max_iter=300):
    """k-Means Lloyd từ tâm cho trước, dừng khi nhãn không đổi (hội tụ hẳn)."""
    C = np.array(C0, dtype=float, copy=True)
    labels_old = None
    it = 0
    for it in range(1, max_iter + 1):
        labels = measures.sq_dists(Z, C).argmin(axis=1)
        for k in range(len(C)):
            if (labels == k).any():
                C[k] = Z[labels == k].mean(axis=0)
        if labels_old is not None and np.array_equal(labels, labels_old):
            break
        labels_old = labels
    return measures.sq_dists(Z, C).argmin(axis=1), C, it


def reference(dataset, K, seed):
    """Tâm k-means++ và k-Means hội tụ của một (bộ dữ liệu, hạt giống): dùng chung cho mọi pipeline."""
    Z = dataset.original_df.values.astype(float)
    C0 = kmeanspp(Z, K, seed)
    labels, C, it = lloyd(Z, C0)
    return {'C0': C0, 'labels': labels, 'centroids': C, 'sse': measures.sse(Z, labels), 'iters': it}


class Kmeans:
    """k-Means truyền thống như kmeans_test của test.py (sklearn, n_init = 1, cùng tâm k-means++)."""

    def __init__(self, dataset, conf):
        self.dataset = dataset
        self.K = conf['K']
        self.max_iterations = conf.get('max_iterations', 5)
        self.sc_tresh = conf.get('sc_tresh', 1e-4)
        self.Z = dataset.original_df.values.astype(float)
        self.final_labels = None
        self.ite = 0
        self.SSE_list = []
        self.times = []

    def _fit(self, C0, max_iter):
        kw = {'tol': self.sc_tresh} if self.sc_tresh != 0 else {}
        km = KMeans(n_clusters=self.K, n_init=1, max_iter=max_iter, init=C0, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')          # cảnh báo "chưa hội tụ" khi max_iter nhỏ là chủ ý
            km.fit(self.Z)
        return km

    def run(self, initial_centroids):
        C0 = np.array(initial_centroids, dtype=float, copy=True)
        start = time.time()
        km = self._fit(C0, self.max_iterations)
        self.times.append(time.time() - start)
        self.ite = int(km.n_iter_)
        self.final_labels = km.labels_
        self.centroids = km.cluster_centers_
        # SSE theo vòng: chạy lại với max_iter = 1..n_iter (tất định vì cùng tâm đầu, n_init = 1)
        self.SSE_list = [measures.sse(self.Z, self._fit(C0, t).labels_) for t in range(1, self.ite + 1)]
        return self.final_labels

    def summary(self, reference=None):
        row = {'iterations': self.ite, 'converged': self.ite < self.max_iterations,
               'assign_acc_mean': 1.0, 'assign_acc_first': 1.0, 'ceiling_first': 1.0, 'ceiling_mean': 1.0,
               'regret_mean': 0.0, 'sampling_err_mean': 0.0, 'sim_paper': 100.0,
               'shots_total': np.nan, 'circuits_total': np.nan, 'useful_fraction': np.nan}
        row.update(measures.final_metrics(self.Z, self.dataset.ground_truth, self.final_labels, reference))
        return row

    def iteration_rows(self):
        return [{'iter': t + 1, 'sse_iter': s, 'assign_acc': 1.0, 'ceiling': 1.0, 'shots_iter': 0,
                 'circuits_iter': 0} for t, s in enumerate(self.SSE_list)]


class DeltaKmeans:
    """δ-k-Means (bài gốc, Algorithm 1; deltakmeans.py): mô phỏng cổ điển của q-means có sai số δ."""

    def __init__(self, dataset, conf, seed=123):
        self.dataset = dataset
        self.K = conf['K']
        self.delta = float(conf.get('delta', 0.0))
        self.max_iterations = conf.get('max_iterations', 5)
        self.sc_tresh = conf.get('sc_tresh', 1e-4)
        self.Z = dataset.original_df.values.astype(float)
        self.rng = np.random.default_rng(seed)
        self.ite = 0
        self.SSE_list, self.acc_list = [], []
        self.centroids = self.old_centroids = None

    def computing_cluster(self):
        d2 = measures.sq_dists(self.Z, self.centroids)
        close = np.abs(d2 - d2.min(axis=1, keepdims=True)) <= self.delta
        return np.array([self.rng.choice(np.flatnonzero(row)) for row in close])

    def stop_condition(self):
        if self.old_centroids is None:
            return False
        return np.linalg.norm(self.centroids - self.old_centroids, ord='fro') < self.sc_tresh

    def run(self, initial_centroids):
        self.centroids = np.array(initial_centroids, dtype=float, copy=True)
        while not self.stop_condition():
            self.old_centroids = self.centroids.copy()
            labels = self.computing_cluster()
            exact = measures.sq_dists(self.Z, self.centroids).argmin(axis=1)
            self.acc_list.append(float((labels == exact).mean()))
            for k in range(self.K):
                if (labels == k).any():
                    self.centroids[k] = self.Z[labels == k].mean(axis=0)
            self.SSE_list.append(measures.sse(self.Z, labels))
            self.final_labels = labels
            self.ite += 1
            if self.ite == self.max_iterations:
                break
        return self.final_labels

    def summary(self, reference=None):
        row = {'iterations': self.ite, 'converged': bool(self.stop_condition()),
               'assign_acc_mean': float(np.mean(self.acc_list)), 'assign_acc_first': self.acc_list[0],
               'shots_total': np.nan, 'circuits_total': np.nan, 'useful_fraction': np.nan}
        row.update(measures.final_metrics(self.Z, self.dataset.ground_truth, self.final_labels, reference))
        return row

    def iteration_rows(self):
        return [{'iter': t + 1, 'sse_iter': s, 'assign_acc': a, 'shots_iter': 0, 'circuits_iter': 0}
                for t, (s, a) in enumerate(zip(self.SSE_list, self.acc_list))]
