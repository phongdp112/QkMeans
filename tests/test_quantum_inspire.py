"""hardware_qi.py: biên dịch sang rz, ry, cz; thứ tự bit; hiệu chuẩn; gửi theo lượt; chạy tiếp sau khi bị ngắt.
Không cần tài khoản hay thư viện của Quantum Inspire: dịch vụ được thay bằng LocalClient với cùng giao diện."""
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

import hardware as hw
import hardware_qi as qi
from QKmeans import QKmeans
from backend import exact_probs
from utility import measures


def args(out=None, **kw):
    a = dict(datasets=['iris'], structures=[1, 2, 3], pipelines=['original', 'A+B+C'], records=3, seeds=1, M1=2, shots_base=64,
             full=False, max_iterations=5, out=out, max_seconds=540.0)
    return SimpleNamespace(**{**a, **kw})


def jobs_of(q, pipeline, records):
    ds = hw.get_dataset('iris')
    qk = QKmeans(ds, {'quantization': q, 'pipeline': pipeline, 'M1': 2})
    qk.prepare(hw.get_reference(ds, 3, 123)['C0'], records=records)
    return [(j, qk.make_circuit(j)) for j in qk._jobs_fixed(qk.X, qk.centroids)[0]]


def quiet_chip(**kw):
    return qi.Chip(17, qi.TUNA17, **{**dict(p01=0.0, p10=0.0, cz=0.0, ry=0.0), **kw})


class Service(qi.LocalClient):
    """Dịch vụ giả có thể gặp sự cố: trouble = {số thứ tự lượt: 'mạng' | 'mất'}, bad = mã các mạch hỏng (job thứ mấy)."""
    def __init__(self, chip=None, trouble=None, bad=(), full=0, **kw):
        super().__init__(chip or quiet_chip(), **kw)
        self.trouble, self.bad, self.full, self.log, self.order = dict(trouble or {}), set(bad), full, [], []

    def submit(self, circuits, shots):
        if self.full > 0:
            self.full -= 1
            raise qi.Full('tối đa 5 lượt')
        n, jobs = super().submit(circuits, shots)
        self.order.append(n)
        self.log.append((len(circuits), shots))
        return n, jobs

    def state(self, batch):
        what = self.trouble.get(self.order.index(batch)) if batch in self.order else None
        if what == 'mạng':
            raise ConnectionError('đứt mạng')
        if what == 'mất':
            raise qi.Gone('không có')
        return super().state(batch)

    def results(self, batch, jobs):
        out = super().results(batch, jobs)
        for r, j in zip(out, jobs):
            if j in self.bad:
                r.update(strings=None, error='Lỗi máy chủ')
        return out


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(qi.QIDevice, 'POLL', 0.0)
    monkeypatch.setattr(qi, 'ask', lambda fn, tries=6, wait=0.0, _ask=qi.ask: _ask(fn, tries, 0.0))


def device(folder, service, calibrate=False):
    d = qi.QIDevice(None, service, calibrate=calibrate)
    d.store = hw.Store(folder)
    return d


def table(df):
    return df.set_index(['structure', 'pipeline']).sort_index()


@pytest.mark.parametrize('q', [1, 2, 3])
@pytest.mark.parametrize('pipeline', ['original', 'B', 'C:ucry', 'C', 'C:cap', 'A+B+C'])
def test_compiled_circuit_keeps_the_distribution(q, pipeline):
    """Chỉ còn rz, ry, cz trên đúng các cặp của chip. Không làm tròn góc: phân bố giữ nguyên. Làm tròn 5 độ: mạch gọn lệch dưới
    0,04; mạch gốc có hàng trăm phép quay nên lệch nhiều hơn."""
    job, circ = jobs_of(q, pipeline, [0, 60])[0]
    want = exact_probs(job['layout'], job['records'], job['centroids'])
    for step, limit in ((None, 1e-9), (qi.STEP, 0.12 if pipeline in ('original', 'B') else 0.04)):
        (c, where), = qi.Chip(17, qi.TUNA17, step=step).compile([circ])
        assert set(c.count_ops()) <= {'rz', 'ry', 'cz', 'barrier', 'measure'}
        pairs = [tuple(sorted(c.find_bit(b).index for b in i.qubits)) for i in c.data if i.operation.name == 'cz']
        assert set(pairs) <= set(qi.TUNA17)
        angles = np.array([i.operation.params[0] for i in c.data if i.operation.name in ('rz', 'ry')])
        if step:
            assert np.allclose(angles / step, np.round(angles / step))
        small, keep = shrink(c)
        p = np.zeros(len(want))
        for k, x in enumerate(Statevector(small).probabilities()):
            p[sum(((k >> keep.index(w)) & 1) << b for b, w in enumerate(where))] += x
        assert 0.5 * np.abs(p - want).sum() < limit


def shrink(c):
    """Bỏ các qubit không dùng để tính statevector nhanh; trả về mạch không đo và danh sách qubit còn lại."""
    from qiskit import QuantumCircuit
    keep = sorted({c.find_bit(b).index for i in c.data if i.operation.name != 'barrier' for b in i.qubits})
    out = QuantumCircuit(len(keep))
    for i in c.data:
        if i.operation.name in ('rz', 'ry', 'cz'):
            out.append(i.operation, [keep.index(c.find_bit(b).index) for b in i.qubits])
    return out, keep


@pytest.mark.parametrize('flip', ['ry', 'rz'])
def test_sign_convention_does_not_matter(flip):
    """Máy quay ngược dấu mọi ry, hoặc mọi rz, vẫn cho đúng xác suất đo."""
    from qiskit import QuantumCircuit
    _, circ = jobs_of(2, 'A+B+C', [0])[0]
    small, _ = shrink(qi.Chip(17, qi.TUNA17).compile([circ])[0][0])
    other = QuantumCircuit(small.num_qubits)
    for i in small.data:
        op = i.operation
        q = [small.find_bit(b).index for b in i.qubits]
        getattr(other, op.name)(*([-op.params[0] if op.name == flip else op.params[0]] if op.params else []), *q)
    assert np.allclose(Statevector(other).probabilities(), Statevector(small).probabilities())


def test_noiseless_service_matches_ideal():
    """Cả đường gửi với máy không nhiễu: số đếm chỉ lệch phân bố đúng cỡ lấy mẫu cộng làm tròn góc (mạch gốc lệch nhiều hơn)."""
    a = args(records=6, shots_base=512, pipelines=['original', 'A', 'RM', 'C', 'A+B+C', 'A+B+C+RM', 'A+B+C+D'])
    s = Service()
    df, note = hw.run_env(a, device(None, s, calibrate=True))
    assert note is None and len(df) == 21 and max(n for n, _ in s.log) == 5
    t, ideal = table(df), table(hw.run_env(a, hw.ExactDevice(hw.Store()))[0])
    limit = np.array([0.12 if p in ('original', 'A', 'RM', 'A+B+C+D') else 0.04 for _, p in t.index])
    assert (t.tvd < ideal.tvd + limit).all() and (t.q_rmse < ideal.q_rmse + limit).all()
    for st in ('q1:1', 'q1:k', 'qM:k'):                # pipeline chung mạch đọc cùng dãy shot
        assert t.loc[(st, 'original'), 'tvd'] == t.loc[(st, 'A'), 'tvd'] == t.loc[(st, 'RM'), 'tvd']


@pytest.mark.parametrize('break_after', [0, 2])
def test_resume_after_interrupt(tmp_path, break_after):
    """Ctrl+C khi đang chờ: chạy lại lấy kết quả cũ bằng mã lượt, không gửi lại lượt nào, ra đúng bảng như chạy một mạch."""
    a = args(structures=[1], pipelines=['original', 'A+B+C', 'C:cap'])
    whole = Service()
    ref, _ = hw.run_env(a, device(str(tmp_path / 'lien'), whole))
    s = Service()
    d, seen = device(str(tmp_path / 'ngat'), s), []
    collect = d.collect

    def broken(rec):
        seen.append(rec)
        if len(seen) > break_after:
            raise KeyboardInterrupt
        return collect(rec)
    d.collect = broken
    df, note = hw.run_env(a, d)
    assert 'bị ngắt' in note and len(df) < 3
    d = device(str(tmp_path / 'ngat'), s)
    d.resume()
    df, note = hw.run_env(a, d)
    assert note is None and sum(n for n, _ in s.log) == sum(n for n, _ in whole.log)
    assert {k: len(v) for k, v in d.store.shots.items()} == {k: len(v) for k, v in hw.Store(str(tmp_path / 'lien')).shots.items()}


def test_lost_connection(tmp_path):
    """Đứt mạng khi chờ: lượt vẫn được coi là đã gửi; có mạng lại thì lấy tiếp, không gửi thêm."""
    a = args(structures=[1], pipelines=['C:cap'])
    s = Service(trouble={1: 'mạng'})
    df, note = hw.run_env(a, device(str(tmp_path / 'm'), s))
    assert 'mất kết nối' in note and not len(df) and len(s.log) == 2
    d = device(str(tmp_path / 'm'), s)
    with pytest.raises(hw.Lost):
        d.resume()
    s.trouble = {}
    d = device(str(tmp_path / 'm'), s)
    d.resume()
    df, note = hw.run_env(a, d)
    assert note is None and len(df) == 1 and len(s.log) == 2


def test_failed_circuit_is_sent_again(tmp_path):
    """Một mạch hỏng: gửi lại đúng mạch đó một lần. Hỏng tiếp: dừng, báo lý do, giữ phần đã đo."""
    a = args(structures=[1], pipelines=['C:cap'])
    s = Service(bad=[10001])
    df, note = hw.run_env(a, device(str(tmp_path / 'a'), s))
    assert note is None and len(df) == 1 and [n for n, _ in s.log] == [5, 4, 1]
    s = Service(bad=[10001, 10020])
    df, note = hw.run_env(a, device(str(tmp_path / 'b'), s))
    assert 'hỏng hai lần' in note and 'Lỗi máy chủ' in note and not len(df)
    d = device(str(tmp_path / 'b'), s)
    d.resume()
    df, note = hw.run_env(a, d)
    assert note is None and len(df) == 1 and [n for n, _ in s.log] == [5, 4, 1, 1]


def test_batch_gone_from_the_server(tmp_path):
    """Máy chủ không còn lượt đã gửi: các mạch của nó được gửi lại."""
    a = args(structures=[1], pipelines=['C:cap'])
    s = Service(trouble={0: 'mất'})
    df, note = hw.run_env(a, device(str(tmp_path / 'm'), s))
    assert note is None and len(df) == 1 and [n for n, _ in s.log] == [5, 4, 5]


def test_waits_when_the_queue_is_full(monkeypatch):
    a, s = args(structures=[1], pipelines=['C:cap']), Service(full=3)
    df, note = hw.run_env(a, device(None, s))
    assert note is None and len(df) == 1
    monkeypatch.setattr(qi.QIDevice, 'PATIENCE', -1)
    df, note = hw.run_env(a, device(None, Service(full=99)))
    assert 'hàng đợi của tài khoản đã đầy' in note


def test_shots_above_the_machine_limit():
    """Máy chỉ cho 100 shot mỗi mạch: mạch được gửi nhiều lần, kho có đủ số shot, mỗi shot một lần."""
    a, s = args(structures=[2], pipelines=['A+B+C']), Service(max_shots=100)
    d = device(None, s)
    df, note = hw.run_env(a, d)
    assert note is None and {len(v) for v in d.store.shots.values()} == {192} and s.log == [(3, 100), (3, 92)]


def test_calibration_finds_the_bad_parts():
    """Một qubit đọc sai 30% và một cặp cz sai 15%: hiệu chuẩn thấy cả hai, và mạch được đặt tránh chúng."""
    cz = {p: 0.01 for p in qi.TUNA17}
    cz[4, 8] = 0.15
    p01 = np.full(17, 0.02)
    p01[9] = 0.30
    chip = qi.Chip(17, qi.TUNA17, p01=p01, p10=0.05, cz=cz)
    groups = qi.matchings(chip.pairs)
    assert len(groups) == 4 and sorted(p for g in groups for p in g) == chip.pairs
    assert all(len({q for p in g for q in p}) == 2 * len(g) for g in groups)
    s = Service(chip)
    d = device(None, s, calibrate=True)
    df, note = hw.run_env(args(structures=[1], pipelines=['A+B+C', 'A+B+C+RM'], records=3), d)
    assert note is None and len(df) == 2
    c = d.store.calibration[-1]
    got = {tuple(p): e for p, e in c['cz']}
    assert abs(c['p01'][9] - 0.30) < 0.03 and np.abs(np.delete(c['p01'], 9) - 0.02).max() < 0.02
    assert got[4, 8] == max(got.values()) > 0.10 and np.median(list(got.values())) < 0.02
    for i in d.store.info.values():
        assert 9 not in i['qubits'] and not {4, 8} <= set(i['qubits'])
        assert i['p01'] == [c['p01'][q] for q in i['qubits']] and i['p10'] == [c['p10'][q] for q in i['qubits']]
    assert [n for n, _ in s.log[:2]] == [5, 3] and d.calibrated == c['at']      # 8 mạch hiệu chuẩn, chỉ đo một lần


def test_readout_is_measured_with_neighbours_down_and_up():
    """Mỗi qubit được chuẩn bị ở 0 và ở 1, mỗi trường hợp một lần có mọi láng giềng ở 0 và một lần có mọi láng giềng ở 1."""
    chip = quiet_chip()
    flip = qi.patterns(chip)
    for q in range(17):
        near = [a + b - q for a, b in chip.pairs if q in (a, b)]
        seen = {(bool(f[q]), frozenset(f[near].tolist())) for f in flip}
        assert seen == {(x, frozenset([y])) for x in (False, True) for y in (False, True)}
    names = [c.name for c in qi.calibration_circuits(chip)]
    assert len(names) == 8 and names[:4] == ['tat_ca_0', 'tat_ca_1', 'ban_co_a', 'ban_co_b']


def test_two_way_readout_error_reaches_RM():
    """RM dùng riêng hai chiều lỗi đọc (0 thành 1, 1 thành 0) của đúng các qubit đã đo."""
    chip = quiet_chip(p01=0.02, p10=0.20)
    a = args(structures=[1], pipelines=['A+B+C', 'A+B+C+RM'], records=6, shots_base=2048)
    t = table(hw.run_env(a, device(None, Service(chip), calibrate=True))[0])
    assert t.loc[('q1:1', 'A+B+C+RM'), 'q_rmse'] < 0.5 * t.loc[('q1:1', 'A+B+C'), 'q_rmse']


def test_pieces_of_a_circuit():
    """Mô phỏng từng phần rời nhau rồi ghép lại cho cùng phân bố như mô phỏng cả mạch."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    c = QuantumCircuit(QuantumRegister(17, 'q'), ClassicalRegister(17, 'b'))
    c.ry(np.pi, 3)
    c.ry(np.pi / 2, [0, 1])
    c.cz(0, 1)
    c.ry(-np.pi / 2, 1)
    c.measure([0, 1, 3, 16], [0, 1, 3, 16])
    assert len(qi.pieces(c)) == 3
    v = qi.Model(quiet_chip()).run([c], 2000, 1)[0]
    assert set(np.unique(v)) == {8, 11} and abs((v == 8).mean() - 0.5) < 0.05


def test_check_of_the_machine(capsys):
    """Lệnh test: đạt với máy bình thường; máy trả bit theo thứ tự ngược thì bị phát hiện."""
    made = [(circ, exact_probs(job['layout'], job['records'], job['centroids'])) for job, circ in jobs_of(1, 'A+B+C', [0])]
    example = max(made, key=lambda m: m[1].max())
    assert qi.self_test(qi.LocalClient(), example) and 'KHÔNG ĐẠT' not in capsys.readouterr().out

    class Backwards(qi.LocalClient):
        def results(self, batch, jobs):
            return [{**r, 'strings': [x[::-1] for x in r['strings']]} for r in super().results(batch, jobs)]
    assert not qi.self_test(Backwards(), example) and 'KHÔNG ĐẠT' in capsys.readouterr().out
    noisy = qi.Chip(17, qi.TUNA17, p01=0.02, p10=np.where(np.arange(17) == 6, 0.8, 0.05), cz=0.3)
    assert qi.self_test(qi.LocalClient(noisy), example) and 'đang nhiễu' in capsys.readouterr().out


@pytest.mark.parametrize('exc, kind', [(ConnectionError('x'), 'net'), (FileNotFoundError('Please connect using the CLI.'), 'login'),
                                       (type('AuthorisationError', (Exception,), {})('x'), 'login'),
                                       (type('ApiException', (Exception,), {'status': 429})('x'), 'full'),
                                       (type('ApiException', (Exception,), {'status': 401})('x'), 'login'),
                                       (type('ApiException', (Exception,), {'status': 403})('x'), 'refused'),
                                       (type('ApiException', (Exception,), {'status': 403})('Signature has expired'), 'login'),
                                       (type('ApiException', (Exception,), {'status': 503})('x'), 'net'),
                                       (type('ServerDisconnectedError', (type('ClientError', (Exception,), {}),), {})('x'), 'net'),
                                       (ValueError('khuôn dữ liệu lạ'), 'other'),
                                       (RuntimeError('No (batch)job with id 5'), 'gone')])
def test_error_kinds(exc, kind):
    assert qi._kind(exc) == kind


def test_expired_login_stops_without_losing_work(tmp_path):
    a = args(structures=[1], pipelines=['C:cap'])
    s = Service()
    d = device(str(tmp_path / 'm'), s)
    state = s.state
    s.state = lambda batch: (_ for _ in ()).throw(type('AuthorisationError', (Exception,), {})('refresh'))
    df, note = hw.run_env(a, d)
    assert 'python hardware.py login' in note and not len(df)
    s.state = state
    d = device(str(tmp_path / 'm'), s)
    d.resume()
    df, note = hw.run_env(a, d)
    assert note is None and len(df) == 1 and len(s.log) == 2


def test_offline_machine_only_collects(tmp_path):
    """Máy ngoại tuyến: lượt đã chạy xong vẫn lấy được, lượt còn chờ được để yên, không gửi gì thêm."""
    a = args(structures=[1], pipelines=['C:cap'])
    s = Service(trouble={1: 'mạng'})
    hw.run_env(a, device(str(tmp_path / 'm'), s))
    done = sum(r['status'] == 'done' for r in hw.Store(str(tmp_path / 'm')).jobs)
    s.trouble, info = {}, s.info()
    s.info = lambda: {**info, 'status': 'offline', 'message': 'bảo trì'}
    s.state = lambda batch, n=s.order[1]: 'done' if batch == n else 'queued'
    d = device(str(tmp_path / 'm'), s)
    with pytest.raises(hw.Stop, match='ngoại tuyến .bảo trì.'):
        d.resume()
    assert sum(r['status'] == 'done' for r in d.store.jobs) == done + 1 and len(s.log) == 2
    with pytest.raises(hw.Stop, match='ngoại tuyến'):
        qi.self_test(s, None)


def test_fake_tuna_and_report(tmp_path):
    """sim rồi real --local: bảng so sánh có cả ba nơi chạy, trang báo cáo có bảng hiệu chuẩn."""
    import pandas as pd
    from utility.hardware_report import render
    out = str(tmp_path / 'hardware')
    a = args(out=out, structures=[1])
    hw.run_env(a, hw.ExactDevice(hw.Store()))
    hw.run_env(a, qi.FakeTuna(hw.Store(out + '/FakeTuna17')))
    d = device(out + '/Tuna-17', qi.LocalClient(name='Tuna-17'), calibrate=True)
    hw.run_env(a, d)
    page = open(render(out), encoding='utf-8').read()
    t = pd.read_csv(tmp_path / 'hardware' / 'tables' / 'so_sanh_iris.csv')
    for name in ('Lý tưởng', 'Giả lập FakeTuna17', 'Máy thật Tuna-17'):
        assert t['Sai số q · ' + name].notna().all()
    assert 'Hiệu chuẩn' in page and 'IBM' not in page
    assert len(pd.read_csv(tmp_path / 'hardware' / 'tables' / 'hieu_chuan.csv')) == 17 + 24


def test_rehearsal_never_looks_like_the_real_machine(tmp_path, monkeypatch, capsys):
    """real --local: thư mục, bảng và trang kết quả mang tên FakeTuna17, ghi rõ là giả lập."""
    import pandas as pd
    monkeypatch.chdir(tmp_path)
    hw.main(['real', '--local', 'FakeTuna17', '--records', '2', '--structures', '1', '--pipelines', 'C:cap', '--shots-base', '64'])
    out = tmp_path / 'results' / 'hardware_thu'
    assert 'không có gì được gửi đi' in capsys.readouterr().out
    assert set(pd.read_csv(out / 'step.csv').env) == {'FakeTuna17'} and (out / 'FakeTuna17').is_dir()
    page = (out / 'report.html').read_text(encoding='utf-8')
    assert 'Giả lập FakeTuna17' in page and 'Máy thật Tuna' not in page and 'chỉ trên giả lập' in page


def test_measures_of_ideal_match():
    """TVD của ExactDevice nhỏ: kiểm nhanh rằng các hàm so sánh dùng trong file này đúng chiều."""
    job, _ = jobs_of(1, 'A+B+C', [0])[0]
    P = exact_probs(job['layout'], job['records'], job['centroids'])
    assert measures.tvd(P, 1000 * P) < 1e-12
