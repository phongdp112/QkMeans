import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler, normalize


class Dataset:
    """Đọc dữ liệu giống dataset.py của code gốc (Poggiali et al., TCS 2024):
    chọn đặc trưng -> z-score -> nhúng lên mặt cầu đơn vị (ISP hoặc 2-norm).

    original_df : dữ liệu đã z-score (không gian để tính tâm, SSE, k-Means)
    df          : dữ liệu đã nhúng (đưa vào mạch lượng tử)
    """

    def __init__(self, dataset_name, preprocessing=None):
        self.dataset_name = dataset_name
        self.preprocessing = preprocessing
        self.ground_truth = None
        self.df = None
        self.original_df = self.load_dataset(to_preprocess=False)
        if preprocessing is not None:
            self.df = self.load_dataset(to_preprocess=True)
        else:
            self.df = self.original_df
        self.N = len(self.df.columns)   # số chiều của 1 vecto dữ liệu (sau khi nhúng)
        self.M = len(self.df)           # số vecto dữ liệu

    def load_dataset(self, to_preprocess=True):
        if self.dataset_name == 'iris':
            df = self.load_iris(to_preprocess)
        elif self.dataset_name == 'wine':
            df = self.load_wine(to_preprocess)
        else:
            raise ValueError("Không có bộ dữ liệu '" + str(self.dataset_name) + "' (dùng 'iris' hoặc 'wine')")
        return df

    def load_iris(self, to_preprocess):
        df = datasets.load_iris(as_frame=True).frame
        # đổi tên cột
        df.columns = ["f0", "f1", "f2", "f3", "class"]
        self.ground_truth = df['class']
        # xóa cột class và cột f1 (sepal width) -> còn sepal length, petal length, petal width
        df = df.drop('class', axis=1)
        df = df.drop('f1', axis=1)
        df.columns = ["f0", "f1", "f2"]
        # đưa từng cột của bảng về trung bình 0 và độ lệch chuẩn 1
        df = self.scale(df)
        if to_preprocess:
            df = self.preprocess(df)
        return df

    def load_wine(self, to_preprocess):
        df = datasets.load_wine(as_frame=True).frame
        self.ground_truth = df['target']
        df = df.drop('target', axis=1)
        # giữ 7 đặc trưng có phương sai (thô) lớn nhất, đúng thứ tự như code gốc
        df = df[df.var().sort_values()[6:].index]
        df.columns = ["f0", "f1", "f2", "f3", "f4", "f5", "f6"]
        df = self.scale(df)
        if to_preprocess:
            df = self.preprocess(df)
        return df

    # Hàm đưa từng cột của bảng về trung bình 0 và độ lệch chuẩn 1 (z-scores)
    def scale(self, data):
        scaler = StandardScaler()                                  # tạo bộ chuẩn hoá, chưa tính gì
        data = data.astype(float)
        data.loc[:, :] = scaler.fit_transform(data.loc[:, :])      # tính rồi ghi kết quả về bảng
        return data

    def preprocess(self, df):
        if self.preprocessing == 'ISP':
            df = self.ISP(df)
        elif self.preprocessing == '2-norm':
            df = self.L2_norm(df)
        else:
            raise ValueError("Sai kiểu tiền xử lý: dùng 'ISP' hoặc '2-norm'")
        return df

    def ISP(self, df):
        """Chiếu nổi ngược (inverse stereographic projection), bán kính 1:
        x -> (2x, |x|^2 - 1) / (|x|^2 + 1). Thêm một cột, nên N tăng 1."""
        df = df.copy()
        n = len(df.columns)
        self.N = n + 1
        df['f' + str(n)] = 0.0
        df.iloc[:, :] = embed(df.iloc[:, :n].values, 'ISP')
        return df

    def L2_norm(self, df):
        df = df.copy()
        df.loc[:, :] = normalize(df.loc[:, :])
        return df


def embed(Z, preprocessing='ISP'):
    """Bản numpy của bước nhúng (dùng trong vòng lặp cho nhanh), cho kết quả giống Dataset.ISP / L2_norm."""
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    if preprocessing == 'ISP':
        s = (Z ** 2).sum(axis=1, keepdims=True)
        return np.hstack([2.0 * Z, s - 1.0]) / (s + 1.0)
    if preprocessing == '2-norm':
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return Z / n
    raise ValueError("Sai kiểu tiền xử lý: dùng 'ISP' hoặc '2-norm'")


def euclid_from_q(q, r_norm, c_norm, preprocessing='ISP'):
    """Hướng A: khoảng cách Euclid bình phương trong không gian z-score từ q = P(a=1 | ô).

    Trên mặt cầu q = |X - C|^2 / 4. Với ISP (Eq. 3 của bài, R = 1):
        |x - mu|^2 = (|x|^2 + 1)(|mu|^2 + 1) q
    Với 2-norm:
        |x - mu|^2 = (|x| - |mu|)^2 + 4 |x| |mu| q
    """
    q = np.asarray(q, dtype=float)
    if preprocessing == 'ISP':
        return (r_norm ** 2 + 1.0) * (c_norm ** 2 + 1.0) * q
    if preprocessing == '2-norm':
        return (r_norm - c_norm) ** 2 + 4.0 * r_norm * c_norm * q
    raise ValueError(preprocessing)


def reduce_data(Z, C0, method, pca_dim=2, codebook_size=32, seed=0):
    """Hướng E: giảm dữ liệu trước khi đưa vào phần lượng tử.

    'pca'      : chiếu xuống pca_dim thành phần chính
    'codebook' : thay M bản ghi bằng codebook_size tâm vi cụm (k-Means cổ điển) có trọng số
    'pca+codebook' : cả hai
    Trả về (Z_làm_việc, C0_làm_việc, trọng_số, ánh_xạ bản ghi gốc -> hàng làm việc, thông tin).
    Tâm khởi tạo được chiếu cùng cách nên mọi pipeline xuất phát từ cùng tâm k-means++."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    M = len(Z)
    W, C, mapping, info = Z, C0, np.arange(M), {}
    weights = np.ones(M)
    if method is None or method == 'none':
        return W, C, weights, mapping, info
    parts = method.split('+')
    if 'pca' in parts:
        d = min(pca_dim, Z.shape[1])
        pca = PCA(n_components=d).fit(Z)
        W = pca.transform(Z)
        C = pca.transform(C0)
        info['pca_dim'] = d
        info['explained_variance'] = float(pca.explained_variance_ratio_.sum())
    if 'codebook' in parts:
        B = min(codebook_size, M)
        km = KMeans(n_clusters=B, n_init=1, random_state=seed).fit(W)
        mapping = km.labels_
        weights = np.bincount(mapping, minlength=B).astype(float)
        keep = weights > 0
        remap = -np.ones(B, dtype=int)
        remap[keep] = np.arange(keep.sum())
        W, weights, mapping = km.cluster_centers_[keep], weights[keep], remap[mapping]
        info['codebook_size'] = int(keep.sum())
    return W, C, weights, mapping, info
