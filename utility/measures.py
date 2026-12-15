"""Chỉ tiêu đo lường.

Hai hàm đầu (SSE, check_similarity) giữ nguyên ý nghĩa của utility/measures.py trong code gốc.
Phần sau là bộ chỉ tiêu dùng để so sánh các hướng cải tiến với pipeline gốc và k-Means cổ điển.
Mọi chỉ tiêu chất lượng tính trên toàn bộ M bản ghi gốc trong không gian z-score, bất kể pipeline
bên trong làm gì (ISP, PCA, codebook), nên các pipeline so được với nhau.

Danh mục chỉ tiêu (tên -> hướng tốt):
  sse_ratio         SSE / SSE của k-Means cổ điển hội tụ từ cùng tâm k-means++            (thấp)
  ari_km            ARI giữa nhãn cuối và nhãn của k-Means hội tụ đó                       (cao)
  assign_acc_mean   tỉ lệ bản ghi được gán đúng tâm gần nhất (cùng tâm), trung bình các vòng (cao)
  assign_acc_first  như trên, vòng 1 (tâm k-means++)                                        (cao)
  ceiling_first     như trên nhưng ở shot vô hạn: giới hạn của chính luật quyết định        (cao)
  sampling_err_mean tỉ lệ bản ghi có nhãn khác quyết định ở shot vô hạn (chỉ do lấy mẫu)   (thấp)
  regret_mean       SSE thừa của bước gán so với gán chính xác                              (thấp)
  vmeasure_truth, ari_truth, nmi_truth   khớp với nhãn thật                                 (cao)
  silhouette        silhouette trung bình trên dữ liệu z-score                              (cao)
  sim_paper         SIM (%) của bài: nhãn so với tâm gần nhất trong không gian ISP với tâm MỚI
                    (chỉ để đối chiếu với bảng của bài, không phải bằng chứng gán đúng)    (cao)
  shots_total       tổng shot cả lần chạy                                                    (thấp)
  useful_fraction   tỉ lệ shot rơi vào một ô có nghĩa (và r = 1)                            (cao)
  circuits_total    tổng số mạch gửi đi cả lần chạy                                          (thấp)
  iterations        số vòng đã chạy (max_iterations chặn trên)                              (thấp)
  qubits, cx, depth tài nguyên của một mạch (resources.csv)                                 (thấp)
"""
import numpy as np
from sklearn import metrics as skm


# =============================================================================================
# Hai hàm của code gốc
# =============================================================================================
def SSE(data, centroids, assignment):
    """Tổng bình phương sai số giữa bản ghi và tâm của cụm được gán (data: DataFrame)."""
    sse = 0
    data = data.reset_index(drop=True)
    for index_v, v in data.iterrows():
        c = assignment[index_v]
        sse = sse + np.linalg.norm(np.array(data.iloc[index_v]) - centroids[int(c)]) ** 2
    return sse


def check_similarity(df, centroids, assignment):
    """SIM của bài: % bản ghi có nhãn trùng tâm gần nhất (tính trong không gian của df)."""
    error = 0
    for index_v, item_v in df.reset_index(drop=True).iterrows():
        dists = [np.linalg.norm(np.array(item_v) - centroid) for centroid in centroids]
        if dists.index(min(dists)) != assignment[index_v]:
            error = error + 1
    M = len(df)
    return ((M - error) / M) * 100


# =============================================================================================
# Bộ chỉ tiêu so sánh
# =============================================================================================
BETTER = {
    'sse_ratio': 'lower', 'sse': 'lower', 'ari_km': 'higher', 'nmi_km': 'higher',
    'assign_acc_mean': 'higher', 'assign_acc_first': 'higher', 'ceiling_first': 'higher',
    'ceiling_mean': 'higher', 'regret_mean': 'lower', 'vmeasure_truth': 'higher',
    'ari_truth': 'higher', 'nmi_truth': 'higher', 'silhouette': 'higher', 'sim_paper': 'higher',
    'shots_total': 'lower', 'shots_per_iter': 'lower', 'useful_fraction': 'higher',
    'circuits_total': 'lower', 'circuits_per_iter': 'lower', 'iterations': 'lower',
    'qubits': 'lower', 'cx': 'lower', 'depth': 'lower', 'gates': 'lower', 'wall_s': 'lower',
    'accuracy': 'higher', 'twoq_isa': 'lower', 'sampling_err_mean': 'lower', 'tvd': 'lower', 'tvd_mean': 'lower',
    'success_est': 'higher', 'qpu_seconds_est': 'lower',
}

LABELS_VI = {
    'sse_ratio': 'SSE / SSE k-Means', 'sse': 'SSE', 'ari_km': 'ARI với nhãn k-Means', 'nmi_km': 'NMI với nhãn k-Means',
    'assign_acc_mean': 'Gán đúng tâm gần nhất (TB các vòng)', 'assign_acc_first': 'Gán đúng, vòng 1',
    'ceiling_first': 'Trần ở shot vô hạn, vòng 1', 'ceiling_mean': 'Trần ở shot vô hạn (TB)',
    'regret_mean': 'SSE thừa của bước gán', 'vmeasure_truth': 'V-measure (nhãn thật)',
    'ari_truth': 'ARI (nhãn thật)', 'nmi_truth': 'NMI (nhãn thật)', 'silhouette': 'Silhouette',
    'sim_paper': 'SIM của bài gốc (%)', 'shots_total': 'Tổng shot', 'shots_per_iter': 'Shot mỗi vòng',
    'useful_fraction': 'Tỉ lệ shot hữu ích', 'circuits_total': 'Tổng số mạch', 'circuits_per_iter': 'Số mạch mỗi vòng',
    'iterations': 'Số vòng', 'qubits': 'Qubit', 'cx': 'Cổng CX', 'depth': 'Độ sâu', 'gates': 'Số cổng',
    'wall_s': 'Thời gian chạy (s)', 'accuracy': 'Gán đúng', 'twoq_isa': 'Cổng 2 qubit trên thiết bị',
    'sampling_err_mean': 'Lỗi do lấy mẫu (khác quyết định ở shot vô hạn)', 'tvd': 'Khoảng cách TVD tới phân bố lý tưởng',
    'tvd_mean': 'TVD trung bình mỗi mạch (số đếm so với phân bố lý tưởng)',
    'success_est': 'Xác suất không lỗi ước tính', 'qpu_seconds_est': 'Thời gian QPU ước tính (s)',
}


def sq_dists(Z, C):
    """Bình phương khoảng cách Euclid, kích thước (M, K)."""
    Z, C = np.asarray(Z, dtype=float), np.asarray(C, dtype=float)
    return ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def sse(Z, labels):
    """SSE như QKmeans.SSE của code gốc: tâm = trung bình của từng cụm theo nhãn hiện tại."""
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    total = 0.0
    for k in np.unique(labels):
        P = Z[labels == k]
        total += float(((P - P.mean(axis=0)) ** 2).sum())
    return total


def final_metrics(Z, y, labels, reference=None):
    """Chỉ tiêu cuối của một lần chạy. reference = classical.reference(...) (k-Means hội tụ, cùng tâm đầu)."""
    labels = np.asarray(labels)
    s = sse(Z, labels)
    out = {'sse': s, 'clusters_used': int(len(np.unique(labels)))}
    if reference is not None:
        out['sse_ratio'] = s / reference['sse']
        out['ari_km'] = skm.adjusted_rand_score(reference['labels'], labels)
        out['nmi_km'] = skm.normalized_mutual_info_score(reference['labels'], labels)
    if y is not None:
        y = np.asarray(y)
        out['ari_truth'] = skm.adjusted_rand_score(y, labels)
        out['nmi_truth'] = skm.normalized_mutual_info_score(y, labels)
        out['vmeasure_truth'] = skm.v_measure_score(y, labels)
    out['silhouette'] = skm.silhouette_score(Z, labels) if out['clusters_used'] > 1 else np.nan
    return out


def tvd(p, q):
    """Khoảng cách biến phân toàn phần giữa hai phân bố (để so số đếm của mạch với phân bố lý tưởng)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return 0.5 * float(np.abs(p / p.sum() - q / q.sum()).sum())
