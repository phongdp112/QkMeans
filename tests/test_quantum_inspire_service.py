"""hardware.py với chính thư viện của Quantum Inspire, nói chuyện qua mạng với dịch vụ giả ở tests/fake_service.py.

Mỗi bài chạy các lệnh trong một tiến trình riêng với thư mục người dùng tạm, nên không đụng tới mã đăng nhập thật.
Bỏ qua cả file khi chưa cài requirements-qi.txt.
"""
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

pytest.importorskip('qiskit_quantuminspire')
pytest.importorskip('quantuminspire')

import hardware as hw  # noqa: E402
import hardware_qi as qi  # noqa: E402
from backend import exact_probs  # noqa: E402
from fake_service import Service, read_cqasm  # noqa: E402
from test_quantum_inspire import jobs_of  # noqa: E402
from utility import measures  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = """
import asyncio, sys, webbrowser
webbrowser.open = lambda *a, **k: True
import hardware, hardware_qi as qi
qi.QIDevice.POLL = 0.02
sleep, ask = asyncio.sleep, qi.ask
qi.asyncio.sleep = lambda s: sleep(min(s, 0.02))
qi.ask = lambda fn, tries=6, wait=0.0: ask(fn, tries, 0.02)
"""
REAL = ['real', '--structures', '1', '--pipelines', 'original,C:cap', '--records', '2', '--shots-base', '64']


@pytest.fixture
def service(tmp_path):
    s = Service()
    s.home, s.out = tmp_path / 'home', str(tmp_path / 'out')
    s.home.mkdir()
    yield s
    s.close()


def run(s, *commands, code=''):
    """Chạy lần lượt các lệnh của hardware.py trong một tiến trình -> (mọi chữ in ra, mã thoát)."""
    env = {**os.environ, 'HOME': str(s.home), 'USERPROFILE': str(s.home), 'QI2_DEV_HOST': s.url, 'PYTHONIOENCODING': 'utf-8',
           'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'}
    lines = [HEAD, code] + ['hardware.main(' + repr(list(c) + ['--out', s.out]) + ')' for c in commands]
    r = subprocess.run([sys.executable, '-c', '\n'.join(lines)], env=env, cwd=ROOT, capture_output=True, encoding='utf-8', timeout=300)
    assert 'Traceback' not in r.stderr, r.stderr
    return r.stdout + r.stderr, r.returncode


def batches(s):
    return [r for (k, _), r in s.rows.items() if k == 'batch_jobs']


def test_whole_road(service):
    """login, check, test, real: mọi lượt chạy xong, cả lần chạy nằm trong một project, shot trong kho đúng thứ tự đo."""
    text, code = run(service, ['check'])
    assert code == 1 and 'chưa đăng nhập' in text and 'python hardware.py login' in text
    text, code = run(service, ['login'], ['check'], ['test'], REAL)
    assert code == 0, text
    for part in ('ABCD-EFGH', 'Tuna-17', '7 job đang chờ', 'hoạt động đúng', 'xong 2/2 cấu hình'):
        assert part in text
    assert all(b['status'] == 'finished' and len(b['job_ids']) <= 5 for b in batches(service))
    assert Counter(k for k, _ in service.rows)['projects'] == 2                  # một của test, một của real
    store = hw.Store(os.path.join(service.out, 'Tuna-17'))
    rec = next(r for r in store.jobs if r['keys'])
    for key, j, where in zip(rec['keys'], rec['jobs'], rec['qubits']):
        raw = service.rows[('results', j)]['raw_data']
        mine = [sum(int(s[::-1][q]) << b for b, q in enumerate(where)) for s in raw]
        assert store.shots[key][:len(mine)].tolist() == mine


def test_lost_connection_while_sending(service):
    """Đứt mạng ở từng bước gửi: bước đó được thử lại, không lượt nào bị bỏ dở trong hàng đợi."""
    service.drop = ['POST /batch_jobs', 'POST /commits', 'POST /files', 'POST /jobs', r'PATCH /batch_jobs/\d+/enqueue', 'GET /batch_jobs',
                    r'GET /results/job/\d+']
    text, code = run(service, ['login'], REAL + ['--no-calibration'])
    assert code == 0 and not service.drop, text
    assert {b['status'] for b in batches(service)} == {'finished'}


def test_tokens_are_refreshed_and_a_dead_login_is_reported(service):
    service.lifetime = 1                               # mỗi lời gọi phải làm mới mã đăng nhập, mã làm mới đổi liên tục
    text, code = run(service, ['login'], REAL + ['--no-calibration'])
    assert code == 0 and service.refresh > 10, text
    saved = json.loads((service.home / '.quantuminspire' / 'config.json').read_text())
    assert saved['auths'][service.url]['tokens']['refresh_token'] == 'lam-moi-' + str(service.refresh)
    service.login_alive, before = False, len(batches(service))
    text, code = run(service, REAL + ['--structures', '2', '--no-calibration'])
    assert code == 1 and 'hết hạn đăng nhập' in text and len(batches(service)) == before, text


def test_root_certificates_on_macos(monkeypatch):
    """Trên macOS, kết nối https dùng bộ chứng chỉ của certifi khi người dùng chưa chỉ bộ khác."""
    import ssl
    monkeypatch.delenv('SSL_CERT_FILE', raising=False)
    monkeypatch.setattr(qi.sys, 'platform', 'darwin')
    qi._certificates()
    assert ssl.get_default_verify_paths().cafile == os.environ['SSL_CERT_FILE'] and len(ssl.create_default_context().get_ca_certs()) > 50


def test_two_windows_share_one_login(service):
    """Lệnh check ở cửa sổ khác làm mới mã đăng nhập khi real đang chạy: real đọc lại mã mới, không dùng lại mã cũ."""
    service.lifetime = 1
    other = "import subprocess; c = qi.Client(); subprocess.run([sys.executable, 'hardware.py', 'check'], check=True); print(c.info()['name'])"
    text, code = run(service, ['login'], code='')
    text, code = run(service, code=other)
    assert code == 0 and text.strip().endswith('Tuna-17') and service.reused == 0, text


def test_interrupted_run_collects_what_was_sent(service):
    """Hết hạn đăng nhập khi lượt đầu đang chờ: đăng nhập lại, chạy lại đúng lệnh thì lấy kết quả cũ, không gửi lại."""
    text, code = run(service, ['login'])
    service.polls, first = 10 ** 9, None
    stop = 'qi.QIDevice.wait = lambda self, rec: (_ for _ in ()).throw(KeyboardInterrupt())'
    text, code = run(service, REAL + ['--no-calibration'], code=stop)
    assert code == 1 and 'bị ngắt' in text, text
    first, service.polls = [b['id'] for b in batches(service)], 1
    text, code = run(service, REAL + ['--no-calibration'])
    assert code == 0 and text.count('lấy lại lượt') == len(first), text
    keys = [k for r in hw.Store(os.path.join(service.out, 'Tuna-17')).jobs for k in r['keys']]
    assert len(keys) == len(set(keys)) and {b['status'] for b in batches(service)} == {'finished'}


def test_full_queue_refusal_failed_circuit_offline(service):
    text, code = run(service, ['login'])
    others = [service.add('batch_jobs', status='queued', user_id=5, backend_type_id=7, backend_id=None, queued_at=None, reserved_at=None,
                          finished_at=None, job_ids=[], aggregated_algorithm_type='quantum')[1] for _ in range(5)]
    text, code = run(service, ['test'])
    assert code == 1 and 'đang đầy' in text, text
    for b in others:
        b['status'] = 'finished'
    service.forbid = True
    text, code = run(service, ['test'])
    assert code == 1 and 'chưa được duyệt' in text, text
    service.forbid, service.fail = False, {'quay_60_do'}
    text, code = run(service, ['test'])
    assert code == 1 and 'quay_60_do hỏng trên máy: Quantum backend error' in text, text
    service.status, before = 'offline', len(batches(service))
    for command in (['test'], REAL):
        text, code = run(service, command)
        assert code == 1 and 'ngoại tuyến' in text and len(batches(service)) == before, text


@pytest.mark.parametrize('q, pipeline', [(1, 'C:cap'), (1, 'original'), (2, 'A+B+C'), (3, 'A+B+C')])
def test_cqasm_means_the_same_circuit(q, pipeline):
    """Chương trình cQASM gửi đi cho đúng phân bố của mạch gốc."""
    text, where, P = program(q, pipeline)
    v = qi.Model(qi.Chip(17, qi.TUNA17, p01=0.0, p10=0.0, cz=0.0, ry=0.0)).run([read_cqasm(text)], 4096, 1)[0]
    assert measures.tvd(P, np.bincount(qi.outcomes(v, where), minlength=len(P))) < 0.05


@pytest.mark.parametrize('q, pipeline', [(1, 'C:cap'), (2, 'A+B+C')])
def test_cqasm_in_the_official_simulator(q, pipeline):
    """Như trên, nhưng chạy bằng bộ mô phỏng của chính Quantum Inspire (pip install qxelarator; không có thì bỏ qua)."""
    qx = pytest.importorskip('qxelarator')
    text, where, P = program(q, pipeline)
    r = qx.execute_string(text, iterations=4096, seed=1)
    v = np.repeat(qi.integers(list(r.results)), list(r.results.values()))
    assert measures.tvd(P, np.bincount(qi.outcomes(v, where), minlength=len(P))) < 0.05


def program(q, pipeline):
    from qiskit_quantuminspire import cqasm
    job, circ = jobs_of(q, pipeline, [0, 60])[0]
    (c, where), = qi.Chip(17, qi.TUNA17, step=None).compile([circ])
    return cqasm.dumps(c), where, exact_probs(job['layout'], job['records'], job['centroids'])
