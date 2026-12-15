"""Cấu hình.

PAPER_CONF    cấu hình của bài báo và code gốc (Poggiali et al., TCS 2024, Sec. 5.1; test.py):
              K = 3, M1 = None (= M: qM:k một mạch cho cả tập), shots = None (luật tự động 1024 / K*1024 /
              K*M1*1024, chặn 500.000), sc_tresh = 1e-4, max_iterations = 5, tiền xử lý ISP, tâm k-means++.
PIPELINES     các token pipeline của lưới chính ('kmeans' = k-Means truyền thống như test.py).
EXPERIMENTS   các thí nghiệm dựng sẵn. 'params' giống params của test.py gốc: khoá -> danh sách giá trị,
              chạy mọi tổ hợp. Trong một thí nghiệm, mọi pipeline dùng cùng dữ liệu, cùng tiền xử lý,
              cùng tâm k-means++ cho mỗi hạt giống, cùng luật dừng, cùng luật shot và cùng backend.

Muốn chạy một cấu hình riêng: sửa conf trong main.py hoặc dùng
    python main.py run --dataset wine --quantization 2 --pipeline A+B+C --backend aer
"""

# hạt giống của k-means++ và bộ lấy mẫu; hạt giống đầu tiên là 123 như code gốc
SEEDS = [123 + s for s in range(30)]

PAPER_CONF = {
    'dataset_name': 'iris',        # 'iris' | 'wine'
    'preprocessing': 'ISP',        # 'ISP' (bài gốc) | '2-norm'
    'quantization': 1,             # 1 = q1:1, 2 = q1:k, 3 = qM:k
    'K': 3,
    'M1': None,                    # qM:k: số bản ghi mỗi mạch; None = M (như code gốc)
    'shots': None,                 # None = luật shot của bài
    'shots_base': 1024,            # số shot mỗi cặp bản ghi–tâm trong luật của bài
    'sc_tresh': 1e-4,
    'max_iterations': 5,
    'random_init_centroids': False,
    'pipeline': 'original',        # xem QKmeans.py: original, A, B, C, C:ucry, C:cap, D, E, E:pca, RM, A+B+C+D, ...
    'backend': 'exact',            # exact | aer | aer_noise | fake | ibm
    'seed': 123,
}

PIPELINES = ['kmeans', 'original', 'A', 'B', 'C', 'C:ucry', 'C:cap', 'D', 'E', 'E:pca', 'A+D', 'A+B+C+D']

# pipeline vẽ trên biểu đồ đường (tối đa 8 màu; màu đi theo pipeline, không theo thứ hạng)
LINE_PIPELINES = ['original', 'A', 'B', 'C', 'D', 'E', 'A+D', 'A+B+C+D']

# pipeline của thí nghiệm nhiễu (RM chỉ có tác dụng khi có lỗi đọc)
NOISE_PIPELINES = ['original', 'A', 'C:ucry', 'C', 'A+C', 'A+B+C', 'A+B+C+RM']


def _paper(**over):
    """params của một thí nghiệm = cấu hình bài báo (mỗi khoá một danh sách) + phần thay đổi."""
    p = {k: [v] for k, v in PAPER_CONF.items() if k not in ('dataset_name', 'quantization', 'pipeline', 'seed')}
    p.update({'dataset_name': ['iris', 'wine'], 'quantization': [1, 2, 3], 'pipeline': PIPELINES, 'seed': SEEDS})
    p.update(over)
    return p


EXPERIMENTS = {
    # chạy thử cài đặt (~1 phút)
    'quick': {
        'type': 'grid', 'name': 'Chạy thử', 'out_dir': 'results/quick',
        'params': _paper(seed=SEEDS[:3], pipeline=['kmeans', 'original', 'A', 'C', 'D', 'A+B+C+D']),
    },
    # lưới chính: mọi hướng x 3 cấu trúc x IRIS, WINE x 30 hạt giống, cấu hình bài gốc, mô phỏng chính xác
    'main': {
        'type': 'grid', 'name': 'Lưới chính (cấu hình bài gốc, mô phỏng chính xác, 30 hạt giống)',
        'out_dir': 'results/main', 'params': _paper(),
    },
    # cùng lưới nhưng chạy mạch Qiskit thật trên AerSimulator, đặt cạnh backend exact với cùng cấu hình và
    # hạt giống để đối chiếu. qM:k dùng M1 = 16 (mạch gốc M1 = 150 có 23 qubit và ~35 nghìn CX, mô phỏng
    # Aer quá chậm) cho mọi pipeline và cả hai backend.
    'aer': {
        'type': 'grid', 'name': 'Đối chiếu mạch Qiskit trên Aer với backend exact',
        'out_dir': 'results/aer',
        'params': _paper(backend=['exact', 'aer'], seed=SEEDS[:2], M1=[16], record_tvd=[True],
                         pipeline=['kmeans', 'original', 'A', 'B', 'C', 'C:ucry', 'D', 'A+B+C+D']),
    },
    # một bước gán ở tâm cố định (k-means++ và tâm hội tụ), quét số shot mỗi cặp -> T99
    'shot_sweep': {
        'type': 'shot_sweep', 'name': 'Quét shot (một bước gán, tâm cố định)', 'out_dir': 'results/shot_sweep',
        'params': _paper(seed=SEEDS[:10], pipeline=['original', 'A', 'B', 'C', 'D', 'A+D', 'A+B+C+D']),
        'levels': [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        'centroids': ['kmeans++', 'converged'],
    },
    # chạy trọn thuật toán ở nhiều mức shot mỗi cặp -> đường Pareto chất lượng theo tổng shot
    'budget': {
        'type': 'grid', 'name': 'Đường Pareto theo ngân sách shot', 'out_dir': 'results/budget',
        'params': _paper(seed=SEEDS[:10], shots_base=[64, 128, 256, 512, 1024, 2048],
                         pipeline=['original', 'A', 'B', 'C', 'D', 'E', 'A+D', 'A+B+C+D']),
    },
    # một bước gán dưới nhiễu: khử cực (p1, p2) + lỗi đọc trên Aer, và thiết bị IBM giả FakeKingston.
    # Tập con 24 bản ghi phân tầng; qM:k dùng M1 = 2 để mô phỏng ma trận mật độ vừa bộ nhớ.
    # WINE chỉ q1:1 (WINE q1:k/qM:k cần ma trận mật độ 11-14 qubit, mất nhiều giờ trên máy 2 nhân).
    'noise': {
        'type': 'noise', 'name': 'Độ bền với nhiễu (một bước gán)', 'out_dir': 'results/noise',
        'params': [_paper(seed=SEEDS[:2], M1=[2], dataset_name=['iris'], pipeline=NOISE_PIPELINES),
                   _paper(seed=SEEDS[:2], M1=[2], dataset_name=['wine'], quantization=[1], pipeline=NOISE_PIPELINES)],
        'n_records': 24,
        'noise_levels': [(0, 0, 0), (1e-4, 1e-3, 0), (3e-4, 3e-3, 0), (1e-3, 1e-2, 0), (0, 0, 0.02),
                         (3e-4, 3e-3, 0.02)],
        'devices': ['FakeKingston'],
    },
    # tài nguyên một mạch: qubit, cổng, CX, độ sâu (biên dịch về rx, ry, rz, p, cx như Bảng 6 của bài),
    # số cổng 2 qubit trên FakeKingston và xác suất không lỗi ước tính
    'resources': {
        'type': 'resources', 'name': 'Tài nguyên một mạch', 'out_dir': 'results/resources',
        'params': _paper(seed=SEEDS[:1], pipeline=[p for p in PIPELINES if p != 'kmeans'] + ['B+C']),
        'device': 'FakeKingston',
    },
    # máy IBM thật: mặc định chỉ biên dịch và ước tính thời gian QPU (dry_run). Muốn chạy thật: đặt
    # 'dry_run': False và điền tài khoản (xem README mục 6). 'local_fake' chạy đúng đường mã Sampler trên
    # thiết bị giả tại máy.
    'ibm': {
        'type': 'ibm', 'name': 'Phần cứng IBM (một bước gán)', 'out_dir': 'results/ibm',
        'params': _paper(seed=SEEDS[:1], dataset_name=['iris'], quantization=[1, 2],
                         pipeline=['original', 'A', 'A+B+C', 'A+B+C+RM'], backend=['ibm'],
                         ibm=[{'dry_run': True, 'local_fake': None, 'dry_run_device': 'FakeKingston',
                               'channel': 'ibm_quantum_platform', 'instance': None, 'backend_name': None,
                               'dynamical_decoupling': True, 'twirling': False}]),
        'n_records': 12,
    },
}

# thứ tự chạy của 'python main.py experiment all'
ALL = ['main', 'resources', 'shot_sweep', 'budget', 'aer', 'noise', 'ibm']
