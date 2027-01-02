"""Dịch vụ Quantum Inspire giả, chạy tại 127.0.0.1, trả lời đúng khuôn dữ liệu của dịch vụ thật.

Nhờ nó, tests/test_quantum_inspire_service.py thử được trọn đường đăng nhập, gửi mạch, chờ và lấy kết quả bằng chính thư
viện của Quantum Inspire, không cần mạng hay tài khoản. Chương trình cQASM nhận được được chạy trên mô hình FakeTuna17.
"""
import base64
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from qiskit import QuantumCircuit

from hardware_qi import TUNA17, Model, tuna17_model

NOW = '2027-01-02T05:00:00Z'
GATES = ['I', 'Rx', 'X', 'X90', 'mX90', 'Ry', 'Y', 'Y90', 'mY90', 'Rz', 'Z', 'S', 'T', 'Sdag', 'Tdag', 'H', 'CZ', 'init',
         'measure', 'reset', 'barrier', 'wait']


def read_cqasm(text):
    """cQASM 3 mà thư viện sinh ra -> mạch Qiskit. Gặp dòng lạ thì báo lỗi, như trình biên dịch thật."""
    c = None
    for line in filter(None, map(str.strip, text.splitlines())):
        q = [int(x) for x in re.findall(r'q\[(\d+)\]', line)]
        if line.startswith('qubit['):
            c = QuantumCircuit(*[int(re.findall(r'\d+', line)[0])] * 2)
        elif re.fullmatch(r'R[yz]\([-+.\de]+\) q\[\d+\]', line):
            getattr(c, line[:2].lower())(float(line[3:line.index(')')]), q[0])
        elif re.fullmatch(r'CZ q\[\d+\], q\[\d+\]', line):
            c.cz(*q)
        elif re.fullmatch(r'b\[\d+\] = measure q\[\d+\]', line):
            c.measure(q[0], int(line[2:line.index(']')]))
        elif not re.match(r'version 3\.0$|bit\[\d+\] b$|barrier ', line):
            raise ValueError('dòng cQASM không hiểu: ' + line)
    return c


class Service:
    """Các thuộc tính ở đầu là công tắc để bài kiểm dựng tình huống: máy tắt, rớt mạng, hết hạn đăng nhập, mạch hỏng."""

    def __init__(self, chip=None):
        self.chip = chip or tuna17_model()
        self.status, self.queue_limit, self.polls = 'idle', 5, 1        # polls: số lần hỏi trước khi lượt chạy xong
        self.drop, self.fail, self.forbid, self.login_alive = [], set(), False, True
        self.issued, self.refresh, self.lifetime, self.reused = set(), 0, 3600, 0       # reused: số lần mã làm mới cũ bị dùng lại
        self.calls, self.rows, self.text, self.asked = [], {}, {}, {}
        self.lock, me = threading.Lock(), self

        class Handler(BaseHTTPRequestHandler):
            def reply(self):
                body = self.rfile.read(int(self.headers.get('Content-Length') or 0)).decode()
                url = urlparse(self.path)
                with me.lock:
                    me.calls.append(self.command + ' ' + url.path)
                    if me.drop and re.fullmatch(me.drop[0], me.calls[-1]):        # cắt kết nối giữa chừng
                        me.drop.pop(0)
                        self.close_connection = True
                        return self.connection.close()
                    code, out = me.answer(self.command, url.path, parse_qs(url.query), body, self.headers.get('Authorization'))
                data = json.dumps(out).encode()
                try:
                    self.send_response(code)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except ConnectionError:                # bên gọi đã bỏ đi
                    pass
            do_GET = do_POST = do_PATCH = reply

            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = 'http://127.0.0.1:' + str(self.server.server_port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def tokens(self):
        """Mã truy cập mới; mã làm mới cũng đổi theo và mã cũ hết dùng được, như máy chủ đăng nhập thật."""
        self.refresh += 1
        part = [base64.urlsafe_b64encode(json.dumps(x).encode()).decode().rstrip('=')
                for x in ({'alg': 'HS256', 'typ': 'JWT'}, {'iat': int(time.time()), 'n': self.refresh})]
        access = '.'.join(part + ['Y2h1a3lnaWE'])
        self.issued.add('Bearer ' + access)
        return {'access_token': access, 'expires_in': self.lifetime, 'refresh_token': 'lam-moi-' + str(self.refresh),
                'token_type': 'Bearer'}

    def add(self, kind, **row):
        row = {'id': 100 + len(self.rows), 'created_on': NOW, **row}
        self.rows[(kind, row['id'])] = row
        return 201, row

    def active(self):
        return [r for (k, _), r in self.rows.items() if k == 'batch_jobs' and r['status'] != 'finished']

    def answer(self, method, path, query, body, auth):
        if path == '/auth_config':
            return 200, {'client_id': 'may-khach', 'audience': 'dich-vu', 'well_known_endpoint': self.url + '/wk'}
        if path == '/wk':
            return 200, {'token_endpoint': self.url + '/token', 'device_authorization_endpoint': self.url + '/device',
                         'revocation_endpoint': self.url + '/revoke'}
        if path == '/device':
            return 200, {'device_code': 'd', 'user_code': 'ABCD-EFGH', 'verification_uri': self.url + '/activate',
                         'verification_uri_complete': self.url + '/activate?user_code=ABCD-EFGH', 'expires_in': 900, 'interval': 0.05}
        if path == '/token':
            form = {k: v[0] for k, v in parse_qs(body).items()}
            if form['grant_type'] == 'refresh_token':
                ok = self.login_alive and form['refresh_token'] == 'lam-moi-' + str(self.refresh)
                self.reused += not ok
                return (200, self.tokens()) if ok else (403, {'error': 'invalid_grant', 'error_description': 'Unknown or invalid refresh token.'})
            if self.calls.count('POST /token') < 3:
                return 403, {'error': 'authorization_pending', 'error_description': 'User has yet to authorize device code.'}
            self.login_alive = True
            return 200, self.tokens()
        page = lambda items: (200, {'items': items, 'total': len(items), 'page': 1, 'size': 50, 'pages': 1})
        if path == '/backend_types/':                  # danh sách máy là công khai, mọi lời gọi khác cần đăng nhập
            return page([self.machine()])
        if auth not in self.issued:
            return 401, {'detail': 'Invalid token'}
        what, *rest = path.strip('/').split('/')
        data = json.loads(body) if body else {}
        if what == 'members':
            return page([{'id': 7, 'team_id': 3, 'user_id': 5, 'role': 'member', 'is_active': True}])
        if what == 'languages':
            return page([{'id': 1, 'name': 'Python', 'version': '3.11'}, {'id': 2, 'name': 'cQASM', 'version': '3.0'}])
        if what == 'backend_types':
            if rest[1:] == ['queue']:
                return 200, {'number_of_jobs_in_queue': 7, 'min_wait_time_in_queue_secs': 9.0, 'avg_wait_time_in_queue_secs': 37625.0,
                             'max_wait_time_in_queue_secs': 80277.0}
            return 200, self.machine()
        if what == 'projects':
            return self.add(what, starred=False, **{k: data[k] for k in ('owner_id', 'name', 'description')})
        if what == 'algorithms':
            return self.add(what, link=None, **{k: data[k] for k in ('project_id', 'type', 'shared', 'name')})
        if what == 'commits':
            return self.add(what, hash='0' * 32, **{k: data[k] for k in ('description', 'algorithm_id')})
        if what == 'files':
            return self.add(what, generated=False, **{k: data.get(k) for k in ('commit_id', 'content', 'language_id', 'compile_stage',
                                                                               'compile_properties', 'name')})
        if what == 'batch_jobs':
            return self.batch(method, rest, query, data)
        if what == 'jobs' and method == 'POST':
            batch = self.rows[('batch_jobs', data['batch_job_id'])]
            if len(batch['job_ids']) >= 5:
                return 409, {'detail': 'Too many jobs in batch job'}
            code, row = self.add(what, algorithm_type='quantum', status='planned', queued_at=None, finished_at=None, session_id='s',
                                 trace_id='t', message='', source='', file_id=data['file_id'], batch_job_id=batch['id'],
                                 number_of_shots=data['number_of_shots'], raw_data_enabled=data['raw_data_enabled'])
            batch['job_ids'].append(row['id'])
            return code, row
        if what == 'jobs':
            row = self.rows.get(('jobs', int(rest[0])))
            return (200, row) if row else (404, {'detail': 'Not found'})
        if what == 'results':
            row = self.rows.get(('results', int(rest[1])))
            return page([row] if row else [])
        return 404, {'detail': 'Not found'}

    def machine(self):
        return {'id': 7, 'name': 'Tuna-17', 'infrastructure': 'On-premise', 'description': '', 'image_id': '', 'is_hardware': True,
                'supports_raw_data': True, 'features': [], 'gateset': GATES, 'nqubits': self.chip.n, 'status': self.status,
                'topology': [list(e) for p in TUNA17 for e in (p, p[::-1])], 'messages': {'Tuna-17': {'content': ''}}, 'enabled': True,
                'default_compiler_config': {'decomposition': [], 'mapping': [], 'optimization': [], 'routing': []},
                'default_number_of_shots': 8192, 'max_number_of_shots': 131072, 'identifier': 'tuna_17', 'protocol_version': 2,
                'job_execution_time_limit': 300.0, 'max_jobs_per_batch_job': 5, 'batchjobs_per_queue_limit': self.queue_limit}

    def batch(self, method, rest, query, data):
        if method == 'POST':
            if self.forbid:
                return 403, {'detail': 'You do not have access to this backend type'}
            if len(self.active()) >= self.queue_limit:
                return 429, {'detail': 'Too many batch jobs in the queue'}
            return self.add('batch_jobs', status='planned', user_id=5, backend_type_id=data['backend_type_id'], backend_id=None,
                            queued_at=None, reserved_at=None, finished_at=None, job_ids=[], aggregated_algorithm_type='quantum')
        row = self.rows.get(('batch_jobs', int(rest[0] if rest else query['id'][0])))
        if rest == [str(row and row['id']), 'enqueue']:
            row['status'] = 'queued'
            return 200, row
        if row and row['status'] in ('queued', 'running'):
            self.asked[row['id']] = self.asked.get(row['id'], 0) + 1
            row['status'] = 'running'
            if self.asked[row['id']] >= self.polls:
                self.execute(row)
        items = [row] if row else []
        return 200, {'items': items, 'total': len(items), 'page': 1, 'size': 50, 'pages': 1}

    def execute(self, batch):
        model = Model(self.chip)
        for j in batch['job_ids']:
            job = self.rows[('jobs', j)]
            file = self.rows[('files', job['file_id'])]
            self.text[j] = file['content']
            if file['name'] in self.fail:
                self.fail.discard(file['name'])
                job['status'], job['message'] = 'failed', 'Quantum backend error'
                continue
            shots, job['status'] = job['number_of_shots'], 'completed'
            raw = [format(x, '0' + str(self.chip.n) + 'b') for x in model.run([read_cqasm(file['content'])], shots, j)[0]]
            self.rows[('results', j)] = {'id': j, 'created_on': NOW, 'job_id': j, 'execution_time_in_seconds': 2.6 + 5.3e-4 * shots,
                                         'shots_requested': shots, 'shots_done': shots, 'results': {s: raw.count(s) for s in set(raw)},
                                         'raw_data': raw if job['raw_data_enabled'] else None}
        batch['status'], batch['finished_at'] = 'finished', NOW
