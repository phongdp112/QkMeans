"""Điểm vào.

    python main.py                         ví dụ nhanh: IRIS, ISP, q1:1, pipeline gốc (sửa conf bên dưới)
    python main.py run --dataset wine --quantization 2 --pipeline A+B+C --backend aer
    python main.py experiment main         chạy một thí nghiệm của config.EXPERIMENTS (quick, main, aer, ...)
    python main.py experiment all          chạy lần lượt mọi thí nghiệm trong config.ALL
    python main.py report results/main     vẽ lại bảng, biểu đồ, report.html từ CSV đã có
    python main.py pipelines               xem mỗi token pipeline bật những gì
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # chạy được cả khi đặt PYTHONSAFEPATH

import numpy as np  # noqa: E402

import config  # noqa: E402
from QKmeans import QKmeans, full_conf, parse_pipeline  # noqa: E402
from backend import DryRun  # noqa: E402
from classical import Kmeans, reference  # noqa: E402
from dataset import Dataset  # noqa: E402


def run_single(conf):
    """Một lần chạy, in kết quả như print_result của code gốc, kèm k-Means từ cùng tâm."""
    ds = Dataset(conf['dataset_name'], conf['preprocessing'])
    ref = reference(ds, conf['K'], conf['seed'])
    if conf['random_init_centroids']:
        initial_centroids = ds.original_df.sample(n=conf['K'], random_state=conf['seed']).values
    else:
        initial_centroids = ref['C0']                      # kmeans_plusplus(original_df, K, random_state=seed)

    if conf['pipeline'] == 'kmeans':
        km = Kmeans(ds, full_conf(conf))
        km.run(initial_centroids)
        s = km.summary(ref)
        print('k-Means: ' + str(km.ite) + ' vòng, SSE ' + str(round(s['sse'], 3)) + ', silhouette '
              + str(round(s['silhouette'], 3)) + ', v-measure ' + str(round(s['vmeasure_truth'], 3)))
        return s

    qk = QKmeans(ds, conf)
    qk.print_params()
    try:
        qk.run(initial_centroids)
    except DryRun as e:
        est = e.args[0]
        print('Dry run trên ' + qk.backend.name + ': một vòng gán cần ' + str(est['circuits']) + ' mạch, '
              + str(est['shots']) + ' shot, ước ~' + str(round(est['qpu_seconds_est'])) + ' giây QPU (cả lần chạy tối đa '
              + str(qk.max_iterations) + ' vòng ≈ ' + str(round(est['qpu_seconds_est'] * qk.max_iterations)) + ' giây); '
              'mạch lớn nhất sau biên dịch: ' + str(est['max_twoq']) + ' cổng 2 qubit, độ sâu ' + str(est['max_depth'])
              + '. Gửi job thật: thêm --ibm-real (xem README mục 6).')
        return est
    qk.print_result()
    s = qk.summary(ref)
    print('Gán đúng tâm gần nhất (TB các vòng): ' + str(round(s['assign_acc_mean'], 3))
          + ' | trần ở shot vô hạn (vòng 1): ' + str(round(s.get('ceiling_first', np.nan), 3))
          + ' | SSE / SSE k-Means: ' + str(round(s['sse_ratio'], 3)) + ' | ARI với k-Means: ' + str(round(s['ari_km'], 3))
          + ' | tỉ lệ shot hữu ích: ' + str(round(s['useful_fraction'], 3)))
    km = Kmeans(ds, full_conf(conf))
    km.run(initial_centroids)
    ks = km.summary(ref)
    print('k-Means cùng tâm đầu: SSE ' + str(round(ks['sse'], 3)) + ', silhouette ' + str(round(ks['silhouette'], 3))
          + ', v-measure ' + str(round(ks['vmeasure_truth'], 3)))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description='q-k-Means (Poggiali et al., TCS 2024) và các hướng cải tiến')
    sub = ap.add_subparsers(dest='cmd')

    r = sub.add_parser('run', help='một lần chạy với cấu hình bài gốc, đổi khoá bằng tham số')
    r.add_argument('--dataset', default=config.PAPER_CONF['dataset_name'], choices=['iris', 'wine'])
    r.add_argument('--preprocessing', default=config.PAPER_CONF['preprocessing'], choices=['ISP', '2-norm'])
    r.add_argument('--quantization', type=int, default=1, choices=[1, 2, 3], help='1 = q1:1, 2 = q1:k, 3 = qM:k')
    r.add_argument('--pipeline', default='original', help="original | kmeans | A | B | C | C:ucry | C:cap | D | E | "
                                                         "E:pca | RM | ghép bằng '+', ví dụ A+B+C+D")
    r.add_argument('--backend', default='exact', choices=['exact', 'aer', 'aer_noise', 'fake', 'ibm'])
    r.add_argument('--K', type=int, default=config.PAPER_CONF['K'])
    r.add_argument('--M1', type=int, default=None)
    r.add_argument('--shots', type=int, default=None, help='bỏ trống = luật shot của bài')
    r.add_argument('--shots-base', type=int, default=1024)
    r.add_argument('--max-iterations', type=int, default=config.PAPER_CONF['max_iterations'])
    r.add_argument('--sc-tresh', type=float, default=config.PAPER_CONF['sc_tresh'])
    r.add_argument('--seed', type=int, default=config.PAPER_CONF['seed'])
    r.add_argument('--p1', type=float, default=0.0, help='aer_noise: lỗi khử cực cổng 1 qubit')
    r.add_argument('--p2', type=float, default=0.0, help='aer_noise: lỗi khử cực cổng 2 qubit')
    r.add_argument('--readout', type=float, default=0.0, help='aer_noise / exact: lỗi đọc mỗi bit')
    r.add_argument('--device', default='FakeKingston', help='fake: tên thiết bị giả của qiskit-ibm-runtime')
    r.add_argument('--ibm-real', action='store_true', help='ibm: gửi job thật (mặc định chỉ dry run)')
    r.add_argument('--ibm-backend', default=None, help='ibm: tên máy, ví dụ ibm_kingston; bỏ trống = máy ít bận nhất')
    r.add_argument('--ibm-instance', default=None, help='ibm: CRN của instance (nếu tài khoản có nhiều instance)')

    e = sub.add_parser('experiment', help='chạy thí nghiệm của config.EXPERIMENTS')
    e.add_argument('name', help='tên thí nghiệm hoặc all: ' + ', '.join(config.EXPERIMENTS))
    e.add_argument('--seeds', type=int, default=None, help='chỉ dùng n hạt giống đầu (chạy thử)')
    e.add_argument('--processes', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    e.add_argument('--out', default=None, help='thư mục kết quả (mặc định theo config)')
    e.add_argument('--ibm-real', action='store_true', help="thí nghiệm 'ibm': gửi job thật thay vì dry run")
    e.add_argument('--ibm-backend', default=None, help="thí nghiệm 'ibm': tên máy, ví dụ ibm_kingston")

    p = sub.add_parser('report', help='vẽ lại báo cáo từ CSV')
    p.add_argument('folder')

    sub.add_parser('pipelines', help='in ý nghĩa của các token pipeline')

    args = ap.parse_args(argv)
    if args.cmd is None:
        # ví dụ như main.py cũ: sửa conf rồi chạy 'python main.py'
        conf = dict(config.PAPER_CONF)
        conf.update({'dataset_name': 'iris', 'quantization': 1, 'pipeline': 'original', 'backend': 'exact'})
        run_single(conf)
        return

    if args.cmd == 'run':
        conf = dict(config.PAPER_CONF)
        conf.update({'dataset_name': args.dataset, 'preprocessing': args.preprocessing,
                     'quantization': args.quantization, 'pipeline': args.pipeline, 'backend': args.backend,
                     'K': args.K, 'M1': args.M1, 'shots': args.shots, 'shots_base': args.shots_base,
                     'max_iterations': args.max_iterations, 'sc_tresh': args.sc_tresh, 'seed': args.seed,
                     'noise': {'p1': args.p1, 'p2': args.p2, 'readout': args.readout}, 'device': args.device,
                     'ibm': {'dry_run': not args.ibm_real, 'backend_name': args.ibm_backend,
                             'instance': args.ibm_instance}})
        run_single(conf)
    elif args.cmd == 'experiment':
        from experiments import run_experiment
        from utility.report import render_index
        names = config.ALL if args.name == 'all' else [args.name]
        if args.ibm_real or args.ibm_backend:
            ibm = config.EXPERIMENTS['ibm']['params']['ibm'][0]
            ibm['dry_run'] = not args.ibm_real
            ibm['backend_name'] = args.ibm_backend or ibm['backend_name']
        for n in names:
            if n not in config.EXPERIMENTS:
                sys.exit("Không có thí nghiệm '" + n + "'. Có: " + ', '.join(config.EXPERIMENTS))
            out = run_experiment(n, out_dir=args.out if len(names) == 1 else None, n_processes=args.processes,
                                 seeds=args.seeds)
            print('index: ' + render_index(os.path.dirname(os.path.abspath(out))))
    elif args.cmd == 'report':
        from utility.report import render, render_index
        folder = args.folder
        if any(os.path.exists(os.path.join(folder, f)) for f in ('runs.csv', 'resources.csv', 'sweep.csv', 'noise.csv',
                                                                  'hardware.csv')):
            print(render(folder))
        else:
            for d in sorted(os.listdir(folder)):
                if os.path.isdir(os.path.join(folder, d)) and os.path.exists(os.path.join(folder, d, 'config_used.json')):
                    print(render(os.path.join(folder, d)))
            print(render_index(folder))
    elif args.cmd == 'pipelines':
        for tok in [t for t in config.PIPELINES if t != 'kmeans'] + ['RM', 'A+B+C+RM']:
            print(tok.ljust(10), parse_pipeline(tok))


if __name__ == '__main__':
    main()
