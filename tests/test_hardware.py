"""hardware.py: mã mạch, kho shot dùng chung, chạy tiếp sau khi bị ngắt, trần phút QPU, bảng so sánh.
Không cần tài khoản IBM: máy thật được thay bằng StatevectorSampler của Qiskit với cùng giao diện Sampler V2."""
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.primitives import StatevectorSampler

import hardware as hw
from QKmeans import QKmeans
from backend import IBMBackend
from dataset import Dataset
from experiments import one_step, stratified


def args(out=None, **kw):
    a = dict(datasets=['iris'], structures=[1, 2, 3], pipelines=hw.STEP_PIPELINES, records=6, seeds=1, M1=2, shots_base=256,
             full=False, max_iterations=5, out=out, max_seconds=540.0)
    return SimpleNamespace(**{**a, **kw})


class Service:
    """Dịch vụ giả: giữ job đã gửi để lấy lại bằng mã job, đếm số shot của từng job. trouble: mã job -> 'mạng' | 'hỏng'."""
    def __init__(self, trouble=None):
        self.done, self.shots, self.trouble = {}, [], dict(trouble or {})

    def job(self, job_id):
        return self.done[job_id]


def ibm_device(folder, service, max_seconds=540.0, break_after=None):
    class Sampler:
        def __init__(self, mode=None):
            self.options = SimpleNamespace(dynamical_decoupling=SimpleNamespace(enable=False))

        def run(self, circuits, shots):
            n = len(service.done)
            res = StatevectorSampler(seed=n).run(circuits, shots=shots).result()
            name = 'job' + str(n)

            def result():
                if name in service.trouble:
                    raise ConnectionError('đứt mạng') if service.trouble[name] == 'mạng' else RuntimeError('job lỗi')
                return res

            def status():
                if service.trouble.get(name) == 'mạng':
                    raise ConnectionError('đứt mạng')
                return 'ERROR' if name in service.trouble else 'DONE'
            job = SimpleNamespace(job_id=lambda: name, result=result, status=status, usage=lambda: 2.0)
            service.done[name] = job
            service.shots.append(shots * len(circuits))
            return job
    d = hw.IBMDevice.__new__(hw.IBMDevice)
    hw.Device.__init__(d, hw.Store(folder))
    d.max_seconds, d.dd, d.name, d.service = max_seconds, True, 'ibm_gia', service
    d.ibm = SimpleNamespace(pm=SimpleNamespace(run=lambda cs: cs), backend=SimpleNamespace(target={}), _sampler_class=lambda: Sampler)
    if break_after is not None:
        collect, seen = d.collect, []

        def broken(job, rec):
            seen.append(rec)
            if len(seen) > break_after:
                raise KeyboardInterrupt
            collect(job, rec)
        d.collect = broken
    return d


def same_circuit(a, b):
    """Cùng dãy cổng, cùng qubit, cùng tham số (UCRYGate của Qiskit không so sánh được bằng ==)."""
    return len(a.data) == len(b.data) and a.num_qubits == b.num_qubits and all(
        x.operation.name == y.operation.name
        and [a.find_bit(t).index for t in x.qubits] == [b.find_bit(t).index for t in y.qubits]
        and [a.find_bit(t).index for t in x.clbits] == [b.find_bit(t).index for t in y.clbits]
        and np.allclose(np.asarray(x.operation.params, dtype=complex), np.asarray(y.operation.params, dtype=complex))
        for x, y in zip(a.data, b.data))


def table(df):
    return df.set_index(['structure', 'pipeline']).sort_index()


def test_equal_key_means_equal_circuit():
    """Cùng mã thì đúng là cùng một mạch; B trùng original ở q1:1 (D = 4) nhưng khác ở q1:k."""
    ds = Dataset('iris', 'ISP')
    C0, idx, seen, keys = ds.original_df.values[[0, 60, 120]], [50, 51], {}, {}
    for q in (1, 2, 3):
        for p in ('original', 'A', 'RM', 'B', 'C:ucry', 'C', 'C:cap', 'A+B+C'):
            qk = QKmeans(ds, {'quantization': q, 'pipeline': p, 'M1': 2})
            qk.prepare(C0, records=idx)
            for j in qk._jobs_fixed(qk.X, qk.centroids)[0]:
                k, circ = hw.circuit_key(j), qk.make_circuit(j)
                assert same_circuit(seen.setdefault(k, circ), circ)
                keys.setdefault((q, p), set()).add(k)
    assert keys[1, 'original'] == keys[1, 'A'] == keys[1, 'RM'] == keys[1, 'B']
    assert not keys[2, 'original'] & keys[2, 'B'] and not keys[2, 'original'] & keys[2, 'C:ucry']


def test_every_pipeline_on_shared_shots():
    """Mọi pipeline chạy hết; trần trùng one_step; original, A, RM đọc cùng số đếm; D không quá ngân sách của luật gốc."""
    a = args()
    dev = hw.ExactDevice(hw.Store())
    df, note = hw.run_env(a, dev)
    assert note is None and len(df) == 3 * len(hw.STEP_PIPELINES)
    t = table(df)
    for st in ('q1:1', 'q1:k', 'qM:k'):
        assert t.loc[(st, 'original'), 'tvd'] == t.loc[(st, 'A'), 'tvd'] == t.loc[(st, 'RM'), 'tvd']
        for p in ('D', 'A+D', 'A+B+C+D'):
            assert t.loc[(st, p), 'shots'] <= t.loc[(st, 'original'), 'shots']
        for p in ('A', 'A+C', 'A+B+C'):
            assert t.loc[(st, p), 'ceiling'] == 1.0
    ds = hw.get_dataset('iris')
    ref, idx = hw.get_reference(ds, 3, 123), stratified(ds.ground_truth, a.records, 123)
    for q, st in ((1, 'q1:1'), (2, 'q1:k'), (3, 'qM:k')):
        r = one_step(ds, hw._conf(a, 'iris', q, 'original', 123), ref['C0'], records=idx)
        assert r['ceiling'] == t.loc[(st, 'original'), 'ceiling'] and r['shots'] == t.loc[(st, 'original'), 'shots']


def test_reader_reads_each_shot_once():
    """D xin thêm shot của cùng một mạch thì đọc tiếp, không đọc lại các shot đã dùng."""
    dev = hw.ExactDevice(hw.Store())
    hub = hw.Hub(dev)
    reader, run = hw.make_step(args(), hub, 'iris', 1, 'D', 123)
    out = []
    hub.run([(reader, run)], lambda k, r: out.append(r))
    assert sum(reader.pos.values()) == out[0]['shots'] and out[0]['rounds'] > 1
    for key, n in reader.pos.items():
        first = np.bincount(dev.store.shots[key][:n], minlength=len(reader.seen[key]))
        assert np.array_equal(first, reader.seen[key]) and n <= dev.store.have(key)


@pytest.mark.parametrize('break_after', [0, 1, 4])
def test_resume_after_interrupt(tmp_path, break_after):
    """Ngắt khi đang chờ job, chạy lại: lấy kết quả cũ bằng mã job, không gửi lại, ra đúng bảng như chạy một mạch."""
    a = args(pipelines=['original', 'A', 'C', 'A+B+C+D'])
    whole = Service()
    ref, _ = hw.run_env(a, ibm_device(str(tmp_path / 'lien'), whole))
    s = Service()
    df, note = hw.run_env(a, ibm_device(str(tmp_path / 'ngat'), s, break_after=break_after))
    assert 'bị ngắt' in note and len(df) < len(ref)
    dev = ibm_device(str(tmp_path / 'ngat'), s)
    dev.resume()
    df, note = hw.run_env(a, dev)
    assert note is None and s.shots == whole.shots
    assert table(df).drop(columns='time').equals(table(ref).drop(columns='time'))


def test_lost_connection_and_failed_job(tmp_path):
    """Đứt mạng khi chờ: job vẫn được coi là đã gửi, lần sau lấy lại, không gửi thêm. Job hỏng: chỉ job đó gửi lại."""
    a = args(pipelines=['original', 'C'])
    s = Service({'job1': 'mạng'})
    df, note = hw.run_env(a, ibm_device(str(tmp_path / 'mang'), s))
    assert 'mất kết nối' in note and set(df.structure) == {'q1:1', 'qM:k'} and len(s.done) == 3
    dev = ibm_device(str(tmp_path / 'mang'), s)
    with pytest.raises(hw.Lost):                       # mạng vẫn chưa có lại
        dev.resume()
    s.trouble = {}
    dev.resume()
    df, note = hw.run_env(a, dev)
    assert note is None and len(df) == 6 and len(s.done) == 3

    s = Service({'job1': 'hỏng'})
    df, note = hw.run_env(a, ibm_device(str(tmp_path / 'hong'), s))
    assert 'hỏng' in note and set(df.structure) == {'q1:1', 'qM:k'}
    dev = ibm_device(str(tmp_path / 'hong'), s)
    dev.resume()
    df, note = hw.run_env(a, dev)
    assert note is None and len(df) == 6 and len(s.done) == 4 and s.shots[3] == s.shots[1]


def test_collecting_a_job_twice(tmp_path):
    """Tắt máy đúng lúc đã lưu shot mà chưa ghi "xong": lần sau lấy lại job đó, shot không bị nhân đôi."""
    s, a = Service(), args(pipelines=['original', 'D'], structures=[1])
    dev = ibm_device(str(tmp_path / 'm'), s)
    hw.run_env(a, dev)
    before = {k: v.copy() for k, v in dev.store.shots.items()}
    dev.store.jobs[-1]['status'] = 'sent'
    dev.store.save()
    again = ibm_device(str(tmp_path / 'm'), s)
    again.resume()
    assert again.store.jobs[-1]['status'] == 'done' and again.store.shots.keys() == before.keys()
    assert all(np.array_equal(again.store.shots[k], v) for k, v in before.items())


def test_budget_limit(tmp_path):
    """Trần giây QPU: dừng trước job vượt trần, giữ phần đã đo; chạy lại thì đi tiếp từ đó."""
    s, a = Service(), args(pipelines=['original', 'C'])
    limit = 2 + 3.5e-4 * 256 * 36 + 1                 # vừa đủ job q1:1
    df, note = hw.run_env(a, ibm_device(str(tmp_path / 'm'), s, max_seconds=limit))
    assert 'vượt trần' in note and list(df.structure) == ['q1:1', 'q1:1'] and len(s.done) == 1
    df, note = hw.run_env(a, ibm_device(str(tmp_path / 'm'), s))
    assert note is None and len(df) == 6 and len(s.done) == 3


def test_large_jobs_are_split(tmp_path):
    """Nhóm nhiều mạch được chia thành nhiều job; kết quả mọi pipeline vẫn đủ."""
    s, a = Service(), args(pipelines=['original', 'C'], structures=[1], shots_base=64)
    dev = ibm_device(str(tmp_path / 'm'), s)
    dev.MAX_CIRCUITS = 10
    df, note = hw.run_env(a, dev)
    assert note is None and len(df) == 2 and s.shots == [640, 640, 640, 384]      # 6 bản ghi x 3 tâm x 2 bộ nạp = 36 mạch


def test_stops_when_instance_runs_out(tmp_path, capsys):
    """Instance hết phút: không gửi job (job sẽ nằm chờ mãi), giữ phần đã đo; đọc được cả đơn vị giây lẫn RU."""
    s, a = Service(), args(pipelines=['original', 'C'])
    dev = ibm_device(str(tmp_path / 'm'), s)
    dev.left = hw.show_quota(SimpleNamespace(usage=lambda: {'usage_remaining_ru': 0.1, 'usage_consumed_ru': 9.9}))
    assert dev.left == pytest.approx(6.0) and 'Còn ~6 giây QPU' in capsys.readouterr().out
    df, note = hw.run_env(a, dev)
    assert 'instance chỉ còn 6 giây' in note and len(df) == 2 and len(s.done) == 1
    assert hw.show_quota(SimpleNamespace(usage=lambda: {'usage_remaining_seconds': 600, 'usage_remaining_ru': 10})) == 600
    assert hw.show_quota(SimpleNamespace(usage=lambda: {'usage_consumed_seconds': 5})) is None
    assert hw.show_quota(SimpleNamespace()) is None


def test_full_algorithm_and_report(tmp_path):
    a = args(out=str(tmp_path / 'hardware'), structures=[1], pipelines=['E', 'A+B+C+E+RM'], full=True, max_iterations=2)
    df, _ = hw.run_env(a, hw.ExactDevice(hw.Store()))
    assert set(df.pipeline) == {'E', 'A+B+C+E+RM'} and (df.shots_total == 2 * 96 * 256).all()
    b = args(out=a.out, structures=[1, 2], pipelines=['original', 'A+B+C'])
    hw.run_env(b, hw.ExactDevice(hw.Store()))
    hw.run_env(b, hw.ExactDevice(hw.Store()))          # chạy lại: thay hàng cũ, không nhân đôi
    from utility.hardware_report import render
    page = open(render(a.out), encoding='utf-8').read()
    assert 'Chưa có số liệu máy thật' in page and 'Trọn thuật toán' in page
    assert (tmp_path / 'hardware' / 'figures' / 'ari_iris.png').exists()
    import pandas as pd
    assert len(pd.read_csv(tmp_path / 'hardware' / 'step.csv')) == 4


def test_report_keeps_configs_apart(tmp_path):
    """Chạy nhiều cấu hình vào một thư mục: mỗi số bản ghi một nhóm hàng, và chỉ so trên các hạt giống có ở mọi nơi."""
    import pandas as pd
    from utility.hardware_report import render
    out = str(tmp_path / 'hardware')
    kw = dict(out=out, structures=[1, 3], pipelines=['original', 'A+B+C'], shots_base=64)
    hw.run_env(args(**kw, records=6, seeds=2), hw.ExactDevice(hw.Store()))
    hw.run_env(args(**kw, records=3), hw.ExactDevice(hw.Store()))
    hw.run_env(args(**kw, records=6), ibm_device(None, Service()))
    render(out)
    t = pd.read_csv(tmp_path / 'hardware' / 'tables' / 'so_sanh_iris.csv')
    assert list(t['Bản ghi']) == [6] * 4 + [3] * 4
    step = pd.read_csv(tmp_path / 'hardware' / 'step.csv')
    want = step[(step.env == 'exact') & (step.n_records == 6) & (step.seed == 123) & (step.pipeline == 'original')]
    want = want.set_index('structure').q_rmse.round(4)      # hàng trong step.csv theo thứ tự chạy xong
    got = t[(t['Bản ghi'] == 6) & (t.Pipeline == 'original')].set_index('Cấu trúc')
    assert dict(got['Sai số q · Lý tưởng']) == dict(want) and got['Sai số q · Máy thật ibm_gia'].notna().all()


def test_ibm_backend_groups_shots():
    """main.py --backend ibm với hướng D: mỗi mức shot một job (qiskit-ibm-runtime >= 0.52 không cho trộn)."""
    ds, s = Dataset('iris', 'ISP'), Service()
    qk = QKmeans(ds, {'quantization': 1, 'pipeline': 'D'})
    qk.prepare(ds.original_df.values[[0, 60, 120]], records=[50, 51])
    jobs, _ = qk._jobs_fixed(qk.X, qk.centroids)
    for k, j in enumerate(jobs):
        j['shots'] = 40 + 10 * (k % 3)
    b = IBMBackend.__new__(IBMBackend)
    super(IBMBackend, b).__init__()
    dev = ibm_device(None, s)
    b.cfg, b.dry_run, b.estimates, b._last_ro = {}, False, [], {}
    b.pm, b.backend, b._sampler_class = dev.ibm.pm, dev.ibm.backend, dev.ibm._sampler_class
    out = b.run(jobs, qk.make_circuit, qk.rng)
    assert [int(c.sum()) for c in out] == [j['shots'] for j in jobs] and len(b.log['jobs']) == 3
