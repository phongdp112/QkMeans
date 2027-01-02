# q-k-Means: pipeline gốc, các hướng cải tiến A–E, RM và k-Means truyền thống

Bộ mã chạy lại thuật toán của Poggiali và cộng sự, *Quantum clustering with k-Means: a hybrid approach*
(Theoretical Computer Science 992 (2024) 114466; code gốc: https://github.com/AlessandroPoggiali/QKmeans) theo đúng
pipeline và cấu hình của code gốc, rồi cho chạy từng hướng cải tiến trên cùng dữ liệu, cùng cấu hình để so sánh với
pipeline gốc và với k-Means truyền thống. Phong cách giữ như repo này: lớp `Dataset`, lớp `QKmeans` nhận `conf`
(dict), các hàm nạp mạch trong `QRAM.py`, `main.py` để chạy.

Bốn yêu cầu và chỗ đáp ứng:

| Yêu cầu | Đáp ứng |
|---|---|
| 1. Cấu hình chạy từng hướng, so với pipeline gốc và k-Means, trên mô phỏng Qiskit và máy thật | `conf['pipeline']` (`original`, `A`, `B`, `C`, `D`, `E`, `RM`, ghép bằng `+`, hoặc `kmeans`); `conf['backend']` (`exact`, `aer`, `aer_noise`, `fake`, `ibm`) |
| 2. Có q1:1, q1:k, qM:k, biến cấu hình chọn từng cái | `conf['quantization']` = 1 (q1:1), 2 (q1:k), 3 (qM:k), đúng tên khoá của code gốc |
| 3. Chỉ tiêu cho thấy hướng nào hơn, kém ở đâu, có trong code, ra bảng và biểu đồ | `utility/measures.py` (danh mục chỉ tiêu), `utility/stats.py` (kiểm định ghép cặp), `utility/report.py` (bảng điểm, bảng, biểu đồ, `report.html`) |
| 4. Chạy trên IRIS và một bộ khác (WINE), cấu hình và dữ liệu giống nhau | `config.EXPERIMENTS`: mọi thí nghiệm chạy IRIS và WINE với cùng tiền xử lý, cùng tâm k-means++ mỗi hạt giống, cùng luật dừng, luật shot, backend |

## 1. Các file

| File | Vai trò | Ứng với code gốc |
|---|---|---|
| `dataset.py` | `Dataset(dataset_name, preprocessing)`: IRIS bỏ sepal width (3 đặc trưng), WINE giữ 7 đặc trưng có phương sai thô lớn nhất, z-score rồi nhúng ISP hoặc 2-norm. `original_df` = z-score, `df` = đã nhúng. Thêm `embed`, `euclid_from_q` (hướng A), `reduce_data` (hướng E) | `dataset.py` |
| `QRAM.py` | Các hàm FF-QRAM của code gốc (`indexing`, `mcry`, `encodeVector`, `buildVectorsState`, `buildCentroidState`), lớp `Layout` (bố cục thanh ghi), chồng chập đều (B), các bộ nạp của hướng C | `QRAM.py` |
| `QKmeans.py` | Lớp `QKmeans(dataset, conf)`: `Qk1_1`, `Qk1_k`, `QkM_k`, dựng mạch, giải mã, phân bổ shot thích ứng (D), `computing_centroids`, `stop_condition`, `run`, các chỉ tiêu | `QKmeans.py` |
| `backend.py` | Nơi chạy mạch: `exact`, `aer`, `aer_noise`, `fake`, `ibm`; khử lỗi đọc (RM) | `execute(...)`, `IBMQ` trong `QKmeans.py` |
| `classical.py` | k-means++ dùng chung, k-Means truyền thống như `kmeans_test` của `test.py`, k-Means hội tụ làm mốc, δ-k-Means | `test.py`, `deltakmeans.py` |
| `config.py` | `PAPER_CONF` (cấu hình bài gốc), danh sách pipeline, các thí nghiệm dựng sẵn | `params` trong `test.py` |
| `experiments.py` | `par_test` (mọi tổ hợp params), quét shot, nhiễu, tài nguyên mạch, phần cứng IBM | `par_test`, `QKmeans_test` trong `test.py` |
| `utility/measures.py` | `SSE`, `check_similarity` của code gốc và bộ chỉ tiêu so sánh | `utility/measures.py` |
| `utility/stats.py`, `utility/report.py` | thống kê ghép cặp; bảng, biểu đồ, `report.html` | (mới) |
| `main.py` | điểm vào dòng lệnh | `main.py`, `test.py` |
| `hardware.py`, `utility/hardware_report.py` | mọi pipeline trên máy lượng tử thật, đặt cạnh đúng các mạch đó trên giả lập | `test_real_hardware` trong `test.py` |
| `hardware_qi.py` | máy thật Tuna-17 của Quantum Inspire: biên dịch sang rz, ry, cz, hiệu chuẩn, gửi theo lượt, giả lập `FakeTuna17` | (mới) |
| `hardware_base.py` | phần chung của hai file trên: mã mạch, kho shot, khuôn của một nơi chạy | (mới) |
| `HUONG_DAN_CHAY.md` | hướng dẫn cài đặt và chạy từng bước, từ giả lập tới máy thật | (mới) |
| `tests/` | 150 phép kiểm (khoảng 2 phút); 3 phép so với repo gốc và 2 phép cần `qxelarator` bị bỏ qua nếu không có chúng | (mới) |

`Qram.py` (bản trùng, chưa xong) đã bỏ.

## 2. Cài đặt

```bash
python3.13 -m venv .venv && source .venv/bin/activate   # Windows: py -3.13 -m venv .venv rồi .venv\Scripts\activate
pip install -r requirements-qi.txt                       # Python 3.12 hoặc 3.13; đủ cho giả lập và máy thật Tuna-17
python -m pytest -q                                      # 145 passed, 5 skipped; khoảng 2 phút
```

Ba file yêu cầu thư viện:

| File | Dùng khi | Python | Qiskit |
|---|---|---|---|
| `requirements-qi.txt` | giả lập và máy thật của Quantum Inspire | 3.12, 3.13 | 2.3.1 |
| `requirements-lock.txt` | giả lập và máy IBM | 3.12 trở lên | 2.6.3 |
| `requirements.txt` | giả lập và máy IBM, không khoá phiên bản | 3.11 trở lên | 2.x |

Đã chạy toàn bộ phép kiểm với hai file đầu trên Python 3.13 (02/01/2027). Từng bước chi tiết, từ cài đặt tới máy thật:
`HUONG_DAN_CHAY.md`.

Code gốc viết cho qiskit 0.39 (`from qiskit import Aer, execute`, `IBMQ.load_account()`); các API này không còn từ
Qiskit 1.0 nên hai bộ mã không chạy chung một môi trường được.

Phép kiểm `test_original_circuit_equals_paper_code` so mạch của mã này với mạch dựng bằng `QRAM.py` của repo gốc.
Nó tìm repo gốc ở `../QKmeans-original` hoặc đường dẫn trong biến `QKMEANS_ORIGINAL`; không thấy thì bỏ qua:

```bash
git clone https://github.com/AlessandroPoggiali/QKmeans.git ../QKmeans-original
pytest -q tests/test_circuits.py
```

## 3. Chạy

```bash
python main.py                         # như main.py cũ: IRIS, ISP, q1:1, pipeline gốc, in kết quả
python main.py run --dataset wine --quantization 2 --pipeline A+B+C
python main.py run --quantization 3 --pipeline original --backend aer --M1 16
python main.py run --pipeline kmeans   # k-Means truyền thống, cùng tâm k-means++
python main.py pipelines               # xem mỗi token pipeline bật những gì
python main.py experiment quick        # thử cả chuỗi thí nghiệm + báo cáo, khoảng 30 giây
python main.py experiment main         # lưới chính -> results/main/report.html
python main.py experiment all          # mọi thí nghiệm trong config.ALL
python main.py report results          # vẽ lại báo cáo từ CSV, thêm results/index.html
```

Trong Python, giống `main.py` cũ:

```python
from dataset import Dataset
from QKmeans import QKmeans
from sklearn.cluster import kmeans_plusplus

ds = Dataset('iris', 'ISP')
conf = {'quantization': 2,            # 1 = q1:1, 2 = q1:k, 3 = qM:k
        'pipeline': 'A+B+C',          # 'original' = pipeline gốc
        'backend': 'aer',             # 'exact' | 'aer' | 'aer_noise' | 'fake' | 'ibm'
        'K': 3, 'M1': None, 'shots': None, 'sc_tresh': 1e-4, 'max_iterations': 5}
C0, _ = kmeans_plusplus(ds.original_df.values, n_clusters=3, random_state=123)
qk = QKmeans(ds, conf)
qk.run(C0)
qk.print_result()
print(qk.summary())                   # mọi chỉ tiêu của lần chạy
```

## 4. Cấu hình (`conf`)

Khoá giữ đúng tên của code gốc; khoá thiếu lấy mặc định của bài (`QKmeans.DEFAULT_CONF`, `config.PAPER_CONF`).

| Khoá | Mặc định (= bài gốc) | Ý nghĩa |
|---|---|---|
| `quantization` | 1 | 1 = q1:1 (một mạch mỗi cặp bản ghi–tâm), 2 = q1:k (một mạch mỗi bản ghi, K tâm chồng chập), 3 = qM:k (một mạch cho M1 bản ghi và K tâm) |
| `K` | 3 | số cụm |
| `M1` | None | qM:k: số bản ghi mỗi mạch; None = M (một mạch cho cả tập, như code gốc) |
| `shots` | None | None = luật của bài: 1024 (q1:1), K·1024 (q1:k), K·M1·1024 (qM:k), chặn 500.000 |
| `shots_base` | 1024 | số 1024 trong luật trên (thí nghiệm quét shot đổi số này) |
| `sc_tresh` | 1e-4 | dừng khi chuẩn Frobenius của hiệu tâm đã nhúng < sc_tresh (0 = không dừng sớm) |
| `max_iterations` | 5 | số vòng tối đa |
| `random_init_centroids` | False | False = k-means++ trên `original_df` (seed), True = lấy ngẫu nhiên K bản ghi |
| `pipeline` | `'original'` | hướng cải tiến, mục 5 |
| `backend` | `'exact'` | nơi chạy, mục 6 |
| `noise` | `{p1: 0, p2: 0, readout: 0}` | `aer_noise`: lỗi khử cực cổng 1, 2 qubit và lỗi đọc; `exact`: chỉ lỗi đọc |
| `device` | `'FakeKingston'` | `fake`: thiết bị IBM giả của qiskit-ibm-runtime |
| `ibm` | `{dry_run: True}` | `ibm`: mục 6 |
| `C_loader`, `B_registers`, `D`, `E` | xem `QKmeans.DEFAULT_CONF` | tham số riêng của từng hướng |
| `seed` | 123 | hạt giống k-means++ và bộ lấy mẫu (123 như code gốc) |

## 5. Pipeline gốc và các hướng

Pipeline là các chữ cái nối bằng `+`, ví dụ `A+B+C+D`; phần sau dấu `:` chọn biến thể.

| Token | Khác pipeline gốc ở đâu | Chỗ trong mã |
|---|---|---|
| `original` | đúng code gốc: FF-QRAM bằng `mcry` chế độ basic, Hadamard trên thanh ghi chỉ số, hậu chọn r = 1, luật quyết định của bài (q1:1: argmin `sqrt(4 − 4·n01/(n01+n11))`; q1:k: argmax số đếm a = 0, ô đệm thắng thì gán cụm 0; qM:k: ô có nghĩa có số đếm lớn nhất), luật shot của bài | `QKmeans.circuit_q1_1/q1_k/qM_k`, `assign_fixed` |
| `A` | đọc cả n0, n1 của từng ô, q̂ = n1/(n0+n1), đổi về khoảng cách Euclid bằng chuẩn cổ điển (ISP: d² = (‖x‖²+1)(‖μ‖²+1)·q̂; 2-norm: d² = (‖x‖−‖μ‖)² + 4‖x‖‖μ‖q̂), chọn tâm có d² nhỏ nhất | `dataset.euclid_from_q`, `QKmeans._score` |
| `B` | chồng chập đều đúng K tâm, M1 bản ghi, N đặc trưng (`UniformSuperpositionGate`) thay Hadamard trên lũy thừa 2: không còn ô đệm vô nghĩa | `QRAM.prepare_index` |
| `C` (= `C:amplitude`) | nạp biên độ tất định bằng cây RY điều khiển đều: bỏ qubit r, bỏ hậu chọn, bỏ ancilla | `QRAM.encode_amplitude` |
| `C:ucry` | cùng trạng thái với FF-QRAM nhưng bằng RY điều khiển đều: còn r và hậu chọn, bỏ ancilla, ít CX hơn nhiều | `QRAM.encode_ucry` |
| `C:cap` | đóng gói biên độ phức: hai đặc trưng thực vào một biên độ phức, bớt một qubit chỉ số | `QRAM.encode_cap` |
| `D` | phân bổ shot thích ứng: chạy theo vòng, loại tâm khi khoảng tin cậy Wilson tách hẳn, dừng sớm bản ghi đã rõ; chặn cứng: mỗi vòng gán không tốn nhiều shot hơn luật của bài | `QKmeans.assign_adaptive` |
| `E` (= `E:codebook`) | thay M bản ghi bằng 32 tâm vi cụm có trọng số (ít mạch, ít shot); nhãn trả lại cho từng bản ghi | `dataset.reduce_data` |
| `E:pca` | giảm chiều bằng PCA (IRIS 2, WINE 3) trước khi nhúng | `dataset.reduce_data` |
| `RM` | khử lỗi đọc: nghịch đảo ma trận nhầm lẫn từng bit trên số đếm; chỉ có tác dụng khi có lỗi đọc | `backend.mitigate_readout` |
| `kmeans` | k-Means truyền thống: `KMeans(n_clusters=K, n_init=1, max_iter=max_iterations, init=C0, tol=sc_tresh)` trên `original_df`, như `kmeans_test` của `test.py` | `classical.Kmeans` |

Hướng D khi không có A xếp hạng theo q̂ (khoảng cách trên mặt cầu), tức vẫn mang sai lệch của ISP; `A+D` bỏ được
sai lệch đó. Hướng E đổi dữ liệu phần lượng tử thấy, nhưng mọi chỉ tiêu vẫn tính trên toàn bộ M bản ghi gốc.

### Lỗi của code gốc đã sửa cho mọi pipeline, kể cả `original`

| Code gốc | Ở đây |
|---|---|
| `computing_centroids` gán `centroids_norm` = chuẩn của tâm **đã nhúng** (luôn bằng 1) từ vòng 2 | chuẩn tính trên tâm z-score; chỉ ảnh hưởng 2-norm q1:1 và hướng A |
| `run(initial_centroids=None)` lấy mẫu từ `df` đã nhúng rồi nhúng lần nữa | lấy mẫu từ `original_df` như `test.py` |
| bộ mô phỏng không có hạt giống | mọi lần lấy mẫu có hạt giống (`conf['seed']`) |
| `encodeVector` đọc `data[j]` trên `Series` có nhãn chuỗi (pandas 3 không còn cho truy cập theo vị trí kiểu này) | truyền mảng numpy |
| `mcry` để Qiskit tự chọn chế độ (Qiskit 2.x chọn khác qiskit 0.39) | ghi rõ `mode='basic'` với đúng n − 2 ancilla, nên số qubit khớp Bảng 6 (5 / 9 / 23) |

Luật dừng giữ đúng code (Frobenius tuyệt đối trên tâm đã nhúng), khác câu chữ ở Sec. 5.1 của bài (thay đổi tương đối).

## 6. Backend: chạy ở đâu

| `backend` | Mô tả | Dùng khi |
|---|---|---|
| `exact` | phân bố đo chính xác của mạch lý tưởng (công thức đóng, đã kiểm bằng `Statevector` tới 1e-9 cho mọi cấu trúc × bộ nạp × chồng chập × tiền xử lý), lấy mẫu đa thức | lưới nhiều hạt giống; nhanh |
| `aer` | mạch Qiskit thật trên `AerSimulator` lý tưởng | xác nhận bằng mạch thật |
| `aer_noise` | như trên với nhiễu khử cực `p1`, `p2` và lỗi đọc `readout` | độ bền với nhiễu |
| `fake` | biên dịch lên thiết bị IBM giả (sơ đồ nối, tập cổng, nhiễu hiệu chuẩn), chạy trên Aer | gần máy IBM thật, không tốn phút QPU |
| `ibm` | máy IBM thật qua `qiskit-ibm-runtime` (Sampler, job mode) | "QRAM thật": mạch FF-QRAM chạy trên QPU thật |

Không có thiết bị QRAM vật lý nào để thuê; "chạy trên QRAM thật" ở đây nghĩa là mạch FF-QRAM (hoặc bộ nạp của hướng C)
được gửi lên một QPU thật.

Chạy thật mọi pipeline bằng `hardware.py`. File này gom các mạch giống nhau của nhiều pipeline, nên 15 pipeline × 3 cấu
trúc trên 12 bản ghi IRIS chỉ cần 405 mạch. Máy mặc định là Tuna-17 của Quantum Inspire (QuTech, Hà Lan): 17 qubit siêu
dẫn, tài khoản miễn phí, không trừ hạn mức.

```bash
python hardware.py login                          # đăng nhập, mở trình duyệt
python hardware.py check                          # các máy, trạng thái, hàng đợi
python hardware.py test                           # 5 mạch nhỏ: thử đường gửi, thứ tự bit, góc quay, cz
python hardware.py plan                           # đếm mạch, lượt gửi, ước tính thời gian; không gửi gì
python hardware.py sim                            # cùng các mạch đó trên giả lập lý tưởng và FakeTuna17
python hardware.py real                           # gửi lên Tuna-17; bị ngắt thì chạy lại đúng lệnh này
python hardware.py compare                        # vẽ lại results/hardware/report.html
```

Lệnh `real` gửi khoảng 93 lượt, mỗi lượt tối đa 5 mạch: ước tính 46 phút tới 2,3 giờ, chưa tính hàng đợi. Trước khi gửi, nó đo
lỗi đọc của từng qubit và lỗi cz của từng cặp bằng 8 mạch nhỏ, đặt mạch vào vùng chip tốt nhất, và đo lại mỗi 45 phút; hướng
RM dùng chính các số đo này. Mạch chỉ gồm rz, ry, cz với góc là bội của 5 độ, đúng lưới góc của chip. `FakeTuna17` là mô hình
nhiễu đơn giản dựng theo số đo trên chip thật của một người dùng, không phải số hiệu chuẩn của QuTech.

Đường gửi đã thử bằng chính thư viện của Quantum Inspire với một dịch vụ giả chạy tại máy (`tests/fake_service.py`), gồm cả rớt
mạng, hết hạn đăng nhập, hàng đợi đầy và mạch hỏng. Chưa có mạch nào chạy trên chip thật.

Máy IBM vẫn dùng được khi truy cập được tài khoản IBM Quantum: thêm `--device ibm_kingston` vào `check`, `plan`, `real` và
`--fake FakeKingston` vào `sim`. Một bước gán mặc định cần 13 job, khoảng 5,5 phút QPU theo công thức ước nhanh của IBM (2 giây
mỗi job cộng 0,35 ms mỗi shot), vừa trong 10 phút miễn phí mỗi 28 ngày của gói Open. Trọn thuật toán của riêng pipeline gốc
(q1:1, 150 bản ghi IRIS, 5 vòng) đã cần khoảng 14 phút QPU, nên phần máy thật mặc định là một bước gán trên 12 bản ghi; `--full`
chạy trọn thuật toán trên dữ liệu đã giảm bằng hướng E.

Hai lệnh cũ vẫn dùng được, mỗi vòng gán chờ kết quả rồi mới đi tiếp và không lưu dở dang:

```bash
python main.py run --quantization 1 --pipeline A+B+C --backend ibm            # dry run: chỉ ước tính giây QPU
python main.py run --quantization 1 --pipeline A+B+C --backend ibm --ibm-real --max-iterations 1
python main.py experiment ibm                                   # một bước gán trên 12 bản ghi, chỉ ước tính
```

Sửa ngày 25/12/2026: từ qiskit-ibm-runtime 0.52, một job chỉ nhận một mức shot, nên hướng D trên `--backend ibm` bị lỗi ở
vòng lấy mẫu thứ hai. `backend.py` nay tách mỗi mức shot thành một job.

## 7. Thí nghiệm dựng sẵn (`config.EXPERIMENTS`)

| Tên | Nội dung | Backend | Ra |
|---|---|---|---|
| `quick` | 3 hạt giống, 5 pipeline, IRIS + WINE, ba cấu trúc | exact | thử cài đặt |
| `main` | lưới chính: 12 pipeline (gồm k-Means) × 3 cấu trúc × IRIS, WINE × 30 hạt giống, cấu hình bài gốc | exact | `runs.csv`, `iters.csv`, bảng điểm, bảng, biểu đồ |
| `aer` | cùng cấu hình nhưng chạy song song `exact` và mạch Qiskit trên `aer` (2 hạt giống, qM:k với M1 = 16) | exact, aer | đối chiếu hai backend, TVD |
| `shot_sweep` | một bước gán ở tâm cố định (k-means++ và tâm hội tụ), 16 → 16.384 shot mỗi cặp | exact | độ đúng theo shot, T99 |
| `budget` | chạy trọn ở 6 mức shot mỗi cặp (64 → 2048) | exact | đường Pareto chất lượng theo tổng shot |
| `noise` | một bước gán trên 24 bản ghi dưới 6 mức nhiễu và FakeKingston (IRIS ba cấu trúc, WINE q1:1, qM:k với M1 = 2) | aer_noise, fake | bảng nhiệt độ gán đúng, TVD |
| `resources` | qubit, cổng, CX, độ sâu của một mạch (biên dịch như Bảng 6), cổng 2 qubit trên FakeKingston | – | `resources.csv`, đối chiếu Bảng 6 |
| `ibm` | một bước gán trên máy IBM (mặc định dry run) | ibm | `hardware.csv` |

`python main.py experiment <tên> --seeds 5` chỉ dùng 5 hạt giống đầu để chạy thử; `--processes` số tiến trình.

Công bằng: trong một thí nghiệm, mọi pipeline dùng cùng dữ liệu (IRIS 3 đặc trưng, WINE 7 đặc trưng như code gốc),
cùng tiền xử lý ISP, cùng tâm k-means++ cho mỗi hạt giống (hạt giống đầu là 123 như code gốc), cùng `max_iterations`,
`sc_tresh`, luật shot và backend. k-Means truyền thống chạy từ đúng các tâm đó.

## 8. Chỉ tiêu đo lường

Mọi chỉ tiêu chất lượng tính trên toàn bộ M bản ghi gốc trong không gian z-score. "Mốc k-Means" = k-Means chạy tới hội
tụ hẳn từ cùng tâm k-means++.

| Chỉ tiêu (cột CSV) | Ý nghĩa | Tốt hơn khi | Cho thấy điểm hơn, kém của |
|---|---|---|---|
| `sse_ratio` | SSE cuối / SSE mốc k-Means | thấp (1 = bằng k-Means) | mọi hướng: chất lượng cụm cuối |
| `ari_km`, `nmi_km` | ARI, NMI giữa nhãn cuối và nhãn mốc k-Means | cao | mọi hướng: có ra cùng phân cụm với k-Means không |
| `assign_acc_mean`, `assign_acc_first` | tỉ lệ bản ghi được gán đúng tâm gần nhất (cùng tâm), trung bình các vòng / vòng 1 | cao | A (bỏ sai lệch ISP), B, C, D (ít nhiễu lấy mẫu) |
| `ceiling_first`, `ceiling_mean` | như trên nhưng ở shot vô hạn: giới hạn của chính luật quyết định | cao | A (đưa trần lên 1); luật gốc bị trần dưới 1 trên IRIS |
| `sampling_err_mean` | tỉ lệ bản ghi có nhãn khác quyết định ở shot vô hạn: phần lỗi chỉ do lấy mẫu | thấp | B, C (nhiều shot hữu ích hơn), D |
| `regret_mean` | SSE thừa của bước gán so với gán chính xác, tương đối | thấp | A, D |
| `shots_total`, `shots_per_iter` | tổng shot cả lần chạy, mỗi vòng | thấp | D (dừng sớm), E (ít bản ghi) |
| `circuits_total` | tổng số mạch gửi đi | thấp | E; D thường tăng số mạch (nhiều vòng nhỏ) |
| `useful_fraction` | tỉ lệ shot rơi vào ô có nghĩa và qua hậu chọn r = 1 | cao | B (bỏ ô đệm), C (bỏ hậu chọn) |
| `iterations`, `converged` | số vòng đã chạy, có dừng trước max_iterations không | thấp | mọi hướng |
| `vmeasure_truth`, `ari_truth`, `nmi_truth` | khớp với nhãn thật của dữ liệu | cao | so với bảng của bài |
| `silhouette` | silhouette trên dữ liệu z-score | cao | so với bảng của bài |
| `sim_paper` | SIM (%) của bài (`check_similarity`): nhãn so với tâm gần nhất trong không gian ISP, với tâm mới | cao | chỉ để đối chiếu với bài (không đo đúng sai của bước gán) |
| `qubits`, `cx`, `depth`, `gates` | tài nguyên một mạch (biên dịch rx, ry, rz, p, cx như Bảng 6) | thấp | C, E; B thêm vài cổng |
| `twoq_isa`, `success_est` | cổng 2 qubit sau định tuyến lên FakeKingston; tích (1 − lỗi) qua mọi cổng | thấp / cao | C trên máy thật |
| `tvd` (noise, ibm), `tvd_mean` (aer) | khoảng cách biến phân toàn phần giữa số đếm và phân bố lý tưởng của cùng mạch | thấp | RM, C dưới nhiễu; đối chiếu exact với Aer |
| `accuracy` (shot_sweep, noise, ibm) | gán đúng ở một bước gán, tâm cố định | cao | mọi hướng; T99 = shot/bản ghi để đạt 99% |

Bảng điểm (`figures/scorecard_*.png`) ghi thay đổi tương đối của trung vị so với pipeline gốc, quy về "dương = tốt hơn",
xanh = tốt hơn, đỏ = kém hơn, xám n.s. = không khác biệt có ý nghĩa (Wilcoxon ghép cặp theo hạt giống, hiệu chỉnh Holm,
α = 0,05). `tables/compare.csv` có đủ trung vị, IQR, hiệu ghép cặp, khoảng tin cậy bootstrap 95%, p, p Holm,
rank-biserial và số lần thắng / hoà / thua.

## 9. Kết quả

Mỗi thí nghiệm ghi vào `results/<tên>/`: `runs.csv` (một hàng một lần chạy), `iters.csv` (một hàng một vòng),
`tables/*.csv` và `*.md` (dán thẳng vào báo cáo), `figures/*.png`, `report.html` (mở bằng trình duyệt), `config_used.json`.
`results/index.html` dẫn tới mọi báo cáo.

### Kết quả của lần chạy ngày 5/12/2026 (máy 2 nhân CPU)

Thời gian: `resources` 98 giây, `main` 205 giây (2.040 lần chạy), `shot_sweep` 185 giây, `budget` 311 giây,
`ibm` (dry run) 12 giây, `aer` 47 phút, `noise` 33 phút.

**Tái lập Bảng 6 của bài** (IRIS, K = 3, M1 = 150, `resources/tables/table6_paper_vs_code.md`): số qubit 5 / 9 / 23 và
số cổng sau biên dịch 405 / 1.249 / 118.819 trùng đúng từng số với bài; độ sâu sau biên dịch 291 / 895 / 84.901 so với
307 / 951 / 90.949 của bài (bộ biên dịch Qiskit 2.x khác qiskit 0.39).

**Lưới chính** (cấu hình bài gốc, 30 hạt giống, trung vị; `main/tables/compare.csv`). SSE / SSE k-Means theo
q1:1 / q1:k / qM:k:

| Pipeline | IRIS | WINE | Tổng shot cả lần chạy, IRIS (gốc 2,3 triệu) |
|---|---|---|---|
| original | 1,22 / 1,22 / 1,22 | 1,02 / 1,10 / 1,16 | 2,3M / 2,3M / 2,3M |
| A | 1,01 / 1,01 / 1,01 | 1,01 / 1,01 / 1,03 | như gốc |
| C (biên độ) | 1,22 / 1,22 / 1,21 | 1,01 / 1,02 / 1,02 | như gốc |
| D | 1,21 / 1,22 / 1,23 | 1,02 / 1,03 / 1,03 | 578k / 611k / 1,1M |
| E (codebook) | 1,22 / 1,22 / 1,24 | 1,03 / 1,06 / 1,05 | 393k / 492k / 492k |
| A+B+C+D | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 | 400k / 399k / 525k |
| k-Means | 1 | 1 | – |

Đọc nhanh: pipeline gốc bị trần ở 87,3% gán đúng trên IRIS và 83,7% trên WINE ngay cả khi shot vô hạn (ISP không bảo
toàn khoảng cách, luật quyết định so trên mặt cầu); A đưa trần lên 100% nên SSE về sát k-Means. C và B tăng tỉ lệ shot
hữu ích (IRIS q1:1: 0,25 → 1,0 với C) và giảm lỗi do lấy mẫu, nhưng không sửa được trần; trên WINE (nhiễu lấy mẫu
nặng hơn) C vẫn cải thiện SSE có ý nghĩa. E giảm tổng shot 79–83% ở mọi ô; D giảm 52–75% trên IRIS nhưng chỉ 4–25%
trên WINE, và D tăng số mạch (nhiều vòng nhỏ).
A+B+C+D tốt nhất ở cả sáu ô. Bảng điểm `main/figures/scorecard_*.png` có đủ mọi ô và mức ý nghĩa.

**Quét shot** (`shot_sweep/tables/t99_*.md`, 10 hạt giống): với tâm hội tụ, A+B+C+D đạt 99% gán đúng từ khoảng
370–590 shot mỗi bản ghi ở cả sáu ô; A cần 6.144–49.152 shot mỗi bản ghi ở q1:1, q1:k và không đạt ở qM:k trong giới hạn
500.000 shot mỗi mạch (IRIS: dừng ở 98% gán đúng); pipeline gốc, B, C, D không đạt ở ô nào (trần 86,3% trên IRIS, 98,9% trên WINE).

**Ngân sách shot** (`budget/figures/pareto.png`): A+B+C+D là pipeline tốn ít shot nhất để SSE ≤ 1,01 × k-Means ở cả sáu ô.

**Mạch Qiskit trên Aer so với backend exact** (`aer/`, 2 hạt giống, qM:k với M1 = 16, 84 cặp lần chạy, 47 phút): trung vị
|Aer − exact| của độ gán đúng là 0,004 (lớn nhất 0,026), của SSE / SSE k-Means là 0,009; TVD giữa số đếm và phân bố lý
tưởng có trung vị 0,0194 ở cả hai backend, tức chênh lệch chỉ là nhiễu lấy mẫu. Cùng 84 lần chạy, exact mất 20 giây,
Aer mất 5.636 giây.

**Nhiễu** (`noise/`, một bước gán, 24 bản ghi, 2 hạt giống, 33 phút). Độ gán đúng (trung vị) trên FakeKingston:

| | IRIS q1:1 | IRIS q1:k | IRIS qM:k (M1 = 2) | WINE q1:1 |
|---|---|---|---|---|
| original | 0,750 | 0,667 | 0,625 | 0,417 |
| A | 0,833 | 0,521 | 0,521 | 0,479 |
| C | 0,771 | 0,792 | 0,792 | 0,667 |
| A+C | 1,000 | 0,979 | 0,979 | 0,958 |
| A+B+C+RM | 1,000 | 1,000 | 0,979 | 1,000 |

A một mình kém đi dưới nhiễu (IRIS q1:1: 1,00 khi lý tưởng, 0,52 khi p2 = 0,01) vì mạch FF-QRAM sâu làm lệch q̂ mà A lại
đổi q̂ thành khoảng cách; ghép với mạch nông của C thì giữ được 0,85–1,00 ở mọi mức nhiễu đã thử. TVD trên FakeKingston:
mạch gốc 0,14–0,39, mạch C 0,010–0,040.

**IBM dry run** (`ibm/`, chưa có tài khoản nên biên dịch lên FakeKingston): một bước gán trên 12 bản ghi IRIS ước tính
khoảng 15 giây QPU mỗi cấu hình, cả 8 cấu hình khoảng 2 phút. Sau định tuyến, mạch q1:1 gốc có 223 cổng hai qubit và độ
sâu 845, mạch A+B+C có 9 và 37; q1:k: 675 / 2.287 so với 46 / 138.
