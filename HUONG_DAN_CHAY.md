# Hướng dẫn cài đặt và chạy toàn bộ pipeline

Cập nhật 25/12/2026. Bản dễ đọc hơn trên web: https://claude.ai/artifact/BN5LMJgEQGEDe4cQYN7LV1

Cài đặt xong, chạy bốn lệnh dưới đây theo thứ tự là có đủ số liệu của mọi pipeline trên giả lập và trên máy IBM thật.

| Chạy gì | Lệnh | Thời gian | Phút QPU |
| --- | --- | --- | --- |
| Giả lập, trọn thuật toán: k-Means và 11 pipeline, 3 cấu trúc, IRIS và WINE | `python main.py experiment all` | 1 giờ 35 phút | 0 |
| Giả lập đúng các mạch sẽ gửi lên máy thật | `python hardware.py sim` | 2 phút | 0 |
| Máy thật, một bước gán: 15 pipeline, 3 cấu trúc, 12 bản ghi IRIS | `python hardware.py real` | tuỳ hàng đợi | 5,5 |
| Máy thật, trọn thuật toán: 2 pipeline đã giảm dữ liệu | `python hardware.py real --full --structures 1 --shots-base 256` | tuỳ hàng đợi | 1,5 |

Hai lệnh máy thật cần khoảng 7 phút QPU, vừa trong [10 phút miễn phí mỗi 28 ngày](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview) của gói Open. Kết quả nằm ở `results/index.html` (giả lập) và `results/hardware/report.html` (giả lập đặt cạnh máy thật).

Thời gian đo trên máy 2 nhân, 8 GB RAM. Số phút QPU là ước tính: đường gửi job đã thử trên thiết bị giả FakeKingston, chưa có job nào chạy trên QPU thật.

## 1. Cài đặt

Cần Python 3.12, 3.13 hoặc 3.14 (tải ở [python.org](https://www.python.org/downloads/)) và khoảng 600 MB ổ đĩa. Giải nén `qkmeans_ban_cuoi.zip` bản ngày 25/12/2026, bản có file `hardware.py`. Mở terminal trong thư mục `QkMeans`, rồi chạy phần ứng với máy của bạn.

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

Nếu PowerShell không cho chạy `Activate.ps1`, gõ lệnh sau rồi kích hoạt lại. Lệnh này chỉ có hiệu lực trong cửa sổ đang mở.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### macOS, Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

Python 3.11 không có đủ các phiên bản đã khoá: thay bằng `pip install -r requirements.txt`. Mỗi lần mở terminal mới phải kích hoạt lại môi trường ảo.

### Kiểm tra cài đặt

```bash
python -m pytest -q
python main.py experiment quick
```

Lệnh đầu phải báo `85 passed, 3 skipped` sau khoảng 30 giây. Lệnh sau chạy khoảng 25 giây và tạo `results/index.html`; mở file này bằng trình duyệt là thấy bảng và biểu đồ.

Ba phép kiểm bị bỏ qua là phép so mạch với mã gốc của bài báo. Muốn chạy cả ba, tải mã gốc về cạnh thư mục `QkMeans` rồi chạy lại pytest:

```bash
git clone https://github.com/AlessandroPoggiali/QKmeans.git ../QKmeans-original
```

## 2. Chạy trên giả lập

Hai lệnh dưới đây ra toàn bộ số liệu giả lập. Lệnh đầu chạy trọn thuật toán và các thí nghiệm phụ; lệnh sau chạy đúng các mạch sẽ gửi lên máy thật.

```bash
python main.py experiment all
python hardware.py sim
```

Lệnh đầu gồm bảy thí nghiệm, mỗi thí nghiệm ghi một thư mục trong `results/`:

| Thí nghiệm | Cho biết | Thời gian | Bảng chính |
| --- | --- | --- | --- |
| `main` | Chất lượng phân cụm của k-Means và 11 pipeline, 30 hạt giống | 3,5 phút | `main/tables/compare.csv` |
| `resources` | Số qubit, số cổng, độ sâu của một mạch | 1,5 phút | `resources/tables/resources.csv` |
| `shot_sweep` | Số shot cần để 99% quyết định gán đúng | 3 phút | `shot_sweep/tables/t99_kmeanspp.csv` |
| `budget` | Chất lượng ở sáu mức shot, từ 64 tới 2048 | 5 phút | `budget/tables/compare.csv` |
| `aer` | Mạch Qiskit trên Aer có khớp mô phỏng chính xác không | 47 phút | `aer/tables/backend_agreement.csv` |
| `noise` | Kết quả khi có nhiễu cổng, lỗi đọc, và trên FakeKingston | 33 phút | `noise/tables/noise.csv` |
| `ibm` | Số mạch và số giây QPU ước tính; không gửi job nào | 12 giây | `ibm/tables/hardware.csv` |

### Chạy từng phần

- Một thí nghiệm: `python main.py experiment main`.
- Chạy thử với ít hạt giống: thêm `--seeds 2`.
- Máy nhiều nhân: thêm `--processes 8`. Mặc định là số nhân trừ một.
- Một cấu hình riêng, in kết quả ra màn hình:

```bash
python main.py run --dataset wine --quantization 2 --pipeline A+B+C --backend aer
```

`--quantization` nhận 1 (q1:1), 2 (q1:k) hoặc 3 (qM:k). `--backend` nhận `exact` (lấy mẫu từ phân bố chính xác), `aer` (mạch Qiskit không nhiễu), `aer_noise` (nhiễu tự đặt) hoặc `fake` (FakeKingston).

## 3. Thiết lập tài khoản IBM Quantum

Gói Open miễn phí cho tối đa 10 phút QPU trong 28 ngày gần nhất, và chỉ tạo được instance ở vùng us-east ([IBM](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview)). Mọi tài khoản gói này dùng được máy `ibm_kingston` ([IBM](https://quantum.cloud.ibm.com/docs/en/guides/changelog-quantum-compute-service)).

1. Mở [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com/) rồi đăng ký hoặc đăng nhập. Tài khoản thử 30 ngày không cần thẻ; tài khoản thường cần thẻ để xác minh ([Qiskit](https://github.com/qiskit-community/qgss-2026/blob/main/FAQ.md)).
2. Chọn vùng us-east ở đầu trang, bấm **Create instance**, chọn gói Open.
3. Tạo API key ở trang chính và chép ngay, vì khoá không hiện lại lần hai. Vào trang **Instances**, chép CRN của instance vừa tạo ([IBM](https://quantum.cloud.ibm.com/docs/en/guides/initialize-account)).
4. Lưu khoá trên máy, chỉ làm một lần. Gõ `python`, dán đoạn dưới đây với khoá và CRN của bạn, rồi gõ `exit()`.

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="API_KEY", instance="CRN", overwrite=True)
```

Kiểm tra bằng lệnh:

```bash
python hardware.py check
```

Lệnh này in số giây QPU còn lại, tên các máy dùng được và số job đang chờ ở mỗi máy.

Khoá nằm ở dạng chữ thường trong `.qiskit/qiskit-ibm.json` thuộc thư mục cá nhân. Đừng lưu trên máy dùng chung, và đừng ghi khoá vào mã hay đẩy lên GitHub.

### Khi cần nhiều hơn 10 phút

- **Thêm 180 phút, một lần duy nhất:** dùng đủ 20 phút trong 12 tháng thì được đăng ký nhận 180 phút cho 12 tháng tiếp theo. Tài khoản thử không được nhận ([IBM](https://www.ibm.com/quantum/blog/open-plan-updates)).
- **Qua giảng viên:** giảng viên xin Classroom Account cho lớp 5–100 sinh viên, mỗi người được 10 phút một tháng và không ai cần thẻ ([IBM](https://ibm.com/quantum/blog/classroom-accounts)).

## 4. Chạy trên máy thật

Mặc định, `hardware.py real` chạy một bước gán của cả 15 pipeline trên 12 bản ghi IRIS, ở ba cấu trúc, hết khoảng 5,5 phút QPU. Chạy trọn thuật toán cho cả 15 pipeline trên 150 bản ghi cần khoảng 110 phút ở mức 256 shot mỗi cặp, nên chỉ làm được khi có 180 phút thêm (mục 3).

15 pipeline gồm original, A, B, C, C:ucry, C:cap, D, E, E:pca, RM, A+C, A+D, A+B+C, A+B+C+RM và A+B+C+D; ý nghĩa từng hướng có trong [báo cáo toán và luồng code](https://claude.ai/artifact/W89itmQeRDfFdkA7P5ZmE6). Pipeline nào dùng chung mạch thì mạch đó chỉ chạy một lần; gửi riêng từng pipeline sẽ tốn khoảng 11,5 phút.

### Bước 1. Xem chi phí, chưa gửi gì

```bash
python hardware.py plan
```

Lệnh in số job, số mạch và số giây QPU ước tính theo công thức của IBM: khoảng 2 giây mỗi job cộng 0,35 ms mỗi shot ([IBM](https://quantum.cloud.ibm.com/docs/guides/estimate-job-run-time)).

### Bước 2. Tập dượt trên thiết bị giả

```bash
python hardware.py real --local FakeKingston --records 3 --structures 1 --pipelines C:cap,A+B+C
```

Lệnh chạy khoảng 2 phút, không cần tài khoản, đi đúng đường mã gửi job. Kết quả ghi riêng vào `results/hardware_thu`, không lẫn với số liệu máy thật.

### Bước 3. Gửi lên máy thật

```bash
python hardware.py real
```

- Máy mặc định là `ibm_kingston`. Muốn máy khác trong danh sách của `check`, thêm `--device` và tên máy.
- Trong lúc chờ hàng đợi, có thể nhấn Ctrl+C hoặc tắt máy. Chạy lại đúng lệnh đó để lấy kết quả; job đã gửi không bị gửi lại.
- Lệnh tự dừng trước khi vượt 540 giây QPU ước tính, hoặc khi instance không còn đủ phút. Phần đã đo vẫn được giữ; chạy lại là đi tiếp.
- Muốn đo lại từ đầu vào một ngày khác, thêm `--out results/hardware_lan2` vào cả `sim` lẫn `real`.

### Bước 4. Trọn thuật toán trên dữ liệu đã giảm

```bash
python hardware.py sim --full --structures 1 --shots-base 256
python hardware.py real --full --structures 1 --shots-base 256
```

Lệnh chạy hai pipeline E và A+B+C+E+RM tới khi thuật toán dừng, tối đa 5 vòng, trên 32 từ mã thay cho 150 bản ghi. Phần giả lập mất khoảng 1 phút; phần máy thật tốn khoảng 1,5 phút QPU.

### Bước 5. Trọn thuật toán cho cả 15 pipeline, khi có 180 phút

```bash
python hardware.py sim --full --pipelines all --shots-base 256
python hardware.py real --full --pipelines all --shots-base 256 --max-seconds 7000
```

Phần máy thật tốn khoảng 110 phút QPU. Phần giả lập ước tính khoảng 5 giờ trên máy 2 nhân, nên để chạy qua đêm. Chỉ làm q1:1 thì thêm `--structures 1` vào cả hai lệnh: khoảng 25 phút giả lập và 30 phút QPU.

### Chọn theo số phút QPU đang có

| Muốn có | Thêm vào lệnh | Job | Phút QPU |
| --- | --- | --- | --- |
| Một bước gán, 6 bản ghi IRIS | `--records 6` | 11 | 2,9 |
| Một bước gán, 12 bản ghi WINE | `--datasets wine` | 14 | 5,4 |
| Một bước gán, 12 bản ghi IRIS (mặc định) | không thêm gì | 13 | 5,5 |
| Một bước gán, 24 bản ghi IRIS | `--records 24` | 16 | 10,2 |
| Một bước gán, 12 bản ghi IRIS, 5 hạt giống | `--seeds 5` | 68 | 27,3 |
| Một bước gán, IRIS và WINE, 3 hạt giống | `--datasets iris,wine --seeds 3` | 84 | 32,6 |
| Trọn thuật toán, cả 15 pipeline, q1:1 | `--full --pipelines all --structures 1 --shots-base 256` | 78 | 29,2 |
| Trọn thuật toán, cả 15 pipeline, ba cấu trúc | `--full --pipelines all --shots-base 256` | 223 | 110,6 |
| Như trên, 1024 shot mỗi cặp như bài gốc | `--full --pipelines all` | 178 | 379,5 |

Thêm cùng tuỳ chọn vào cả `sim` lẫn `real`, nếu không hai bên sẽ đo trên hai tập mạch khác nhau. Mức nào trên 9 phút thì tăng trần cho `real`, ví dụ `--max-seconds 7000` cho mức 110 phút.

## 5. So sánh giả lập với máy thật

Mở `results/hardware/report.html`: mỗi pipeline có kết quả ở ba nơi (lý tưởng, FakeKingston, máy thật), đo trên cùng các mạch. Trang này tự cập nhật sau mỗi lần chạy `sim` hoặc `real`; muốn vẽ lại từ số liệu đã có thì chạy `python hardware.py compare`.

Mọi file dưới đây nằm trong `results/`:

| Muốn so sánh | File | Cột cần nhìn |
| --- | --- | --- |
| Máy thật lệch giả lập bao nhiêu | `hardware/tables/so_sanh_iris.csv` | Sai số q, TVD, Gán đúng |
| Pipeline nào tốn ít tài nguyên hơn | `hardware/tables/tai_nguyen_iris.csv` | Shot, Mạch, Cổng 2 qubit, Độ sâu |
| Kết quả phân cụm trên máy thật | `hardware/tables/tron_thuat_toan.csv` | SSE / SSE k-Means, ARI với k-Means |
| Mã job và số giây QPU đã dùng | `hardware/tables/job_da_gui.csv` | Mã job, QPU thật |
| Pipeline nào hơn pipeline gốc khi không nhiễu | `main/tables/compare.csv` | median, baseline_median, p_holm |
| Số liệu thô để tự vẽ | `hardware/step.csv`, `hardware/full.csv`, `main/runs.csv` | mỗi hàng là một cấu hình |

### Cách đọc

- **Sai số q** là RMSE giữa q̂ đo được và q đúng, trên mọi cặp bản ghi và tâm. Nên dùng cột này để xếp hạng pipeline, vì nó dựa trên 36 giá trị thay vì 12.
- **TVD** là khoảng cách giữa phân bố đo được và phân bố lý tưởng của mạch; 0 là trùng khớp.
- **Gán đúng** với 12 bản ghi thì mỗi bản ghi là 8,3 điểm phần trăm, nên chênh một, hai bản ghi chưa kết luận được gì. Cần chắc hơn thì tăng `--seeds`.

### Số liệu giả lập để đối chiếu

Ở một bước gán trên FakeKingston, sai số q của pipeline gốc gấp 7–12 lần A+B+C. Bảng dưới là kết quả của `python hardware.py sim` với các phiên bản thư viện đã khoá; máy của bạn phải ra gần đúng các số này.

| Cấu trúc | original, lý tưởng | original, FakeKingston | A+B+C, lý tưởng | A+B+C, FakeKingston |
| --- | --- | --- | --- | --- |
| q1:1 | 0,019 | 0,152 | 0,010 | 0,013 |
| q1:k | 0,023 | 0,281 | 0,013 | 0,027 |
| qM:k | 0,032 | 0,313 | 0,015 | 0,044 |

Khi chạy trọn thuật toán ở q1:1 với 256 shot mỗi cặp, A+B+C+RM khớp k-Means nhất trên FakeKingston. A đứng một mình thì hỏng vì nhiễu: ARI với k-Means tụt từ 0,96 xuống 0,13.

| Pipeline | ARI, lý tưởng | ARI, FakeKingston |
| --- | --- | --- |
| original | 0,59 | 0,60 |
| A | 0,96 | 0,13 |
| C | 0,60 | 0,59 |
| A+B+C | 0,96 | 0,88 |
| A+B+C+RM | 0,96 | 0,92 |

## 6. Lỗi thường gặp

Phần lớn lỗi trên máy thật được xử lý bằng cách chạy lại đúng lệnh cũ, vì số liệu đã đo luôn được giữ.

| Thông báo | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| `running scripts is disabled on this system` | PowerShell chặn `Activate.ps1` | Dùng lệnh `Set-ExecutionPolicy` ở mục 1 |
| `No matching distribution found for numpy==2.5.5` | Python cũ hơn 3.12 | Cài Python 3.13, hoặc dùng `requirements.txt` |
| `ModuleNotFoundError: No module named 'qiskit'` | Chưa kích hoạt môi trường ảo | Kích hoạt rồi chạy lại |
| `AccountNotFoundError` | Chưa lưu khoá trên máy này | Làm bước 4 ở mục 3 |
| `401 Unauthorized` | Khoá sai, đã bị xoá, hoặc dán nhầm bearer token | Tạo API key mới, chạy lại `save_account` |
| `Không kết nối được máy` | Sai tên máy, hoặc máy đã ngừng hoạt động | Chạy `python hardware.py check`, chọn tên trong danh sách |
| `sẽ vượt trần 540 giây QPU` | Chạm trần an toàn của một lần chạy | Chạy lại để đi tiếp, hoặc tăng `--max-seconds` |
| `instance chỉ còn … giây QPU` | Hết phút trong 28 ngày gần nhất | Đợi có thêm phút, chạy lại lệnh |
| `đã gửi job`, rồi đứng yên | Job đang nằm trong hàng đợi | Chờ, hoặc Ctrl+C rồi chạy lại lệnh sau |
| `mất kết nối khi chờ job` | Đứt mạng hoặc máy ngủ trong lúc chờ | Chạy lại đúng lệnh; job vẫn còn ở IBM, không tốn thêm phút |
| `job … hỏng` | Job lỗi phía IBM hoặc bị huỷ | Chạy lại lệnh; chỉ job đó được gửi lại |
| `All pubs must have the same number of shots` | Bản mã trước ngày 25/12/2026, hướng D | Tải lại `qkmeans_ban_cuoi.zip` |
