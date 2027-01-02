# Hướng dẫn cài đặt và chạy toàn bộ pipeline

Cập nhật 02/01/2027. Bản dễ đọc hơn trên web: https://claude.ai/artifact/BN5LMJgEQGEDe4cQYN7LV1

Cài đặt xong, chạy bốn lệnh dưới đây theo thứ tự là có đủ số liệu của mọi pipeline trên giả lập và trên máy lượng tử thật Tuna-17 của Quantum Inspire. Máy này miễn phí; mục 3 chỉ cách đăng ký và đăng nhập.

| Chạy gì | Lệnh | Thời gian | Cần tài khoản |
| --- | --- | --- | --- |
| Giả lập, trọn thuật toán: k-Means và 11 pipeline, 3 cấu trúc, IRIS và WINE | `python main.py experiment all` | 1 giờ 35 phút | không |
| Giả lập đúng các mạch sẽ gửi lên máy thật | `python hardware.py sim` | 8 phút | không |
| Thử máy thật bằng 5 mạch nhỏ | `python hardware.py test` | 1–3 phút, cộng hàng đợi | có |
| Máy thật, một bước gán: 15 pipeline, 3 cấu trúc, 12 bản ghi IRIS | `python hardware.py real` | 46 phút – 2,3 giờ, cộng hàng đợi | có |

Kết quả nằm ở `results/index.html` (giả lập) và `results/hardware/report.html` (giả lập đặt cạnh máy thật).

Thời gian giả lập đo trên máy 2 nhân, 8 GB RAM. Thời gian máy thật là ước tính: đường gửi mạch đã thử bằng chính thư viện của Quantum Inspire với một dịch vụ giả chạy tại máy, chưa có mạch nào chạy trên chip thật.

## 1. Cài đặt

Cần Python 3.12 hoặc 3.13 (tải ở [python.org](https://www.python.org/downloads/)) và khoảng 600 MB ổ đĩa. Giải nén `qkmeans_ban_cuoi.zip` bản ngày 02/01/2027, bản có file `hardware_qi.py`, vào một thư mục mới; muốn giữ kết quả cũ thì chép thư mục `results` sang. Mở terminal trong thư mục `QkMeans`, rồi chạy phần ứng với máy của bạn.

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-qi.txt
```

Nếu PowerShell không cho chạy `Activate.ps1`, gõ lệnh sau rồi kích hoạt lại. Lệnh này chỉ có hiệu lực trong cửa sổ đang mở.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### macOS, Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-qi.txt
```

Môi trường này chạy được cả giả lập lẫn máy thật. Python 3.11 hoặc 3.14 không cài được bộ thư viện này: dùng `pip install -r requirements.txt`, và chỉ chạy phần giả lập. Mỗi lần mở terminal mới phải kích hoạt lại môi trường ảo.

### Kiểm tra cài đặt

```bash
python -m pytest -q
python main.py experiment quick
```

Lệnh đầu phải báo `145 passed, 5 skipped` sau khoảng 2 phút. Lệnh sau chạy khoảng 25 giây và tạo `results/index.html`; mở file này bằng trình duyệt là thấy bảng và biểu đồ.

Trong năm phép kiểm bị bỏ qua, ba phép so mạch với mã gốc của bài báo. Muốn chạy ba phép này, tải mã gốc về cạnh thư mục `QkMeans` rồi chạy lại pytest:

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

## 3. Tài khoản Quantum Inspire

Quantum Inspire là dịch vụ của QuTech, Hà Lan. Một tài khoản miễn phí dùng được cả máy thật lẫn giả lập ([Quantum Inspire](https://www.quantum-inspire.com/kbase/managing-your-account/)). Máy dùng ở đây là Tuna-17, chip siêu dẫn 17 qubit, mở từ tháng 4/2026 ([QuTech](https://www.quantum-inspire.com/backends/transmons/)).

### Đăng ký

1. Mở [compute.quantum-inspire.com](https://compute.quantum-inspire.com). Nút **My QI** trên trang chủ cũng dẫn tới đây; trang chủ không có nút đăng ký riêng.
2. Chọn mục đăng ký (**Sign up**), dùng email hoặc tài khoản của một nhà cung cấp có trên trang. Mật khẩu phải từ 8 ký tự, không toàn chữ số, không giống email, không quá phổ biến; mật khẩu không hợp lệ có khi bị từ chối mà không có thông báo ([FAQ](https://www.quantum-inspire.com/faq/)).
3. Bấm đường dẫn trong thư xác nhận. Thư thường tới sau vài phút; quá 10 phút thì xem mục thư rác ([FAQ](https://www.quantum-inspire.com/faq/)).
4. Đăng nhập lại. Thấy trang **Projects** là xong: không cần tạo project, API key hay token.

QuTech xét duyệt tài khoản và chỉ cho dùng vào mục đích phi thương mại. Mạch bạn gửi có thể được họ dùng lại và công khai ([điều khoản](https://www.quantum-inspire.com/terms-and-conditions/)).

### Đăng nhập từ máy của bạn

```bash
python hardware.py login
python hardware.py check
```

Lệnh đầu mở trình duyệt và in một mã. Đăng nhập, so mã trên trang với mã trong terminal, rồi xác nhận. Lệnh sau phải in một dòng cho mỗi máy, kèm trạng thái và hàng đợi, chẳng hạn:

```text
Đã đăng nhập Quantum Inspire. Các máy:
  Tuna-17     máy thật  17 qubit  rảnh; hàng đợi trống; mỗi lượt tối đa 5 mạch; ...
```

Mã đăng nhập nằm trong thư mục `.quantuminspire` thuộc thư mục cá nhân. Đừng lưu trên máy dùng chung, và đừng đẩy lên GitHub. Khi chương trình báo hết hạn đăng nhập, chạy lại `python hardware.py login`.

## 4. Chạy trên máy thật

Mặc định, `hardware.py real` chạy một bước gán của cả 15 pipeline trên 12 bản ghi IRIS, ở ba cấu trúc. Tất cả cần 405 mạch, gửi thành khoảng 93 lượt, mỗi lượt tối đa 5 mạch.

15 pipeline gồm original, A, B, C, C:ucry, C:cap, D, E, E:pca, RM, A+C, A+D, A+B+C, A+B+C+RM và A+B+C+D; ý nghĩa từng hướng có trong [báo cáo toán và luồng code](https://claude.ai/artifact/W89itmQeRDfFdkA7P5ZmE6). Pipeline nào dùng chung mạch thì mạch đó chỉ chạy một lần.

Trước khi gửi, chương trình đo lỗi đọc của từng qubit và lỗi cổng cz của từng cặp bằng 8 mạch nhỏ, rồi đặt các mạch vào vùng chip tốt nhất lúc đó. Việc này lặp lại sau mỗi 45 phút. Hướng RM dùng chính các số đo này để sửa số đếm.

### Bước 1. Thử máy bằng 5 mạch nhỏ

```bash
python hardware.py test
```

Lệnh mất 1–3 phút nếu hàng đợi trống, rồi in sáu phép thử kèm mức cần đạt. Bốn dòng đầu đạt nghĩa là đường gửi và cách đọc kết quả đều đúng. Hai dòng cuối không đạt chỉ nghĩa là chỗ vừa thử trên chip đang nhiễu; lệnh `real` tự tránh chỗ xấu nên vẫn chạy được.

### Bước 2. Giả lập đúng các mạch sẽ gửi

```bash
python hardware.py sim
```

Lệnh chạy khoảng 8 phút trên máy 2 nhân, không cần tài khoản. Nó chạy các mạch hai lần: không nhiễu, và trên `FakeTuna17`, mô hình nhiễu dựng theo số đo một người dùng công bố cho chip thật ([gororoba-quantum](https://github.com/Oichkatzelesfrettschen/gororoba-quantum)). Mô hình này cho mỗi cổng cz mất 3,5% tín hiệu, lỗi đọc 2% và 5%; đây không phải số hiệu chuẩn của QuTech.

Muốn tập dượt cả đường gửi mà chưa cần tài khoản, chạy lệnh dưới đây trong vài giây. Kết quả ghi riêng vào `results/hardware_thu`, không lẫn với số liệu máy thật.

```bash
python hardware.py real --local FakeTuna17 --records 3 --structures 1 --pipelines C:cap,A+B+C
```

### Bước 3. Gửi lên máy thật, q1:1 trước

```bash
python hardware.py real --structures 1
```

q1:1 có mạch nông nhất, nên là nơi máy thật còn phân biệt rõ các pipeline. Lệnh gửi 44 lượt, ước tính 22–66 phút, cộng thời gian hàng đợi.

- Trong lúc chờ, có thể nhấn Ctrl+C hoặc tắt máy. Chạy lại đúng lệnh đó để lấy kết quả; lượt đã gửi không bị gửi lại.
- Hàng đợi có lúc trống, có lúc kéo dài nhiều giờ. Chạy `python hardware.py check` để xem trước khi gửi.
- Muốn đo lại từ đầu vào một ngày khác, thêm `--out results/hardware_lan2` vào cả `sim` lẫn `real`.

### Bước 4. Gửi phần còn lại

```bash
python hardware.py real
```

Lệnh này thêm q1:k và qM:k, ước tính 24–74 phút. Mạch đã đo ở bước 3 không bị gửi lại.

### Bước 5. Trọn thuật toán trên dữ liệu đã giảm, nếu còn thời gian

```bash
python hardware.py sim --full --structures 1 --shots-base 256
python hardware.py real --full --structures 1 --shots-base 256
```

Hai lệnh chạy pipeline E và A+B+C+E+RM tới khi thuật toán dừng, tối đa 5 vòng, trên 32 từ mã thay cho 150 bản ghi. Phần giả lập mất khoảng 1 phút, phần máy thật ước tính 1,6–4,7 giờ. Chỉ cần A+B+C+E+RM thì thêm `--pipelines A+B+C+E+RM` vào cả hai lệnh, còn khoảng 53 phút – 2,6 giờ.

Trọn thuật toán của cả 15 pipeline trên 150 bản ghi cần hơn 4.600 lượt chỉ riêng ở q1:1, tức ít nhất 39 giờ, nên đừng gửi lên máy thật. So sánh này đã có ở phần giả lập, lệnh `python main.py experiment all`.

### Chọn theo thời gian đang có

| Muốn có | Thêm vào lệnh | Lượt gửi | Thời gian, chưa tính hàng đợi |
| --- | --- | --- | --- |
| q1:1, 4 pipeline chính | `--structures 1 --pipelines original,C:cap,A+B+C,A+B+C+RM` | 24 | 12–36 phút |
| q1:1, cả 15 pipeline | `--structures 1` | 44 | 22–66 phút |
| Ba cấu trúc, 6 bản ghi IRIS | `--records 6` | 50 | 25–75 phút |
| Ba cấu trúc, 12 bản ghi WINE | `--datasets wine` | 90 | 45 phút – 2,2 giờ |
| Ba cấu trúc, 12 bản ghi IRIS (mặc định) | không thêm gì | 93 | 46 phút – 2,3 giờ |
| Trọn thuật toán, 2 pipeline giảm dữ liệu, q1:1 | `--full --structures 1 --shots-base 256` | 188 | 1,6–4,7 giờ |
| q1:1, cả 15 pipeline, 5 hạt giống | `--structures 1 --seeds 5` | 222 | 1,9–5,5 giờ |
| Ba cấu trúc, cả 15 pipeline, 5 hạt giống | `--seeds 5` | 456 | 3,8–11,4 giờ |

Thêm cùng tuỳ chọn vào cả `sim` lẫn `real`, nếu không hai bên sẽ đo trên hai tập mạch khác nhau. Cột thời gian tính theo mức 30–90 giây mỗi lượt của Quantum Inspire ([FAQ](https://www.quantum-inspire.com/faq/)). Muốn xem trước một tuỳ chọn khác, thay `real` bằng `plan`: lệnh này chỉ đếm, không gửi gì.

## 5. So sánh giả lập với máy thật

Mở `results/hardware/report.html`: mỗi pipeline có kết quả ở ba nơi (lý tưởng, FakeTuna17, máy thật Tuna-17), đo trên cùng các mạch. Trang này tự cập nhật sau mỗi lần chạy `sim` hoặc `real`; muốn vẽ lại từ số liệu đã có thì chạy `python hardware.py compare`.

Mọi file dưới đây nằm trong `results/`:

| Muốn so sánh | File | Cột cần nhìn |
| --- | --- | --- |
| Máy thật lệch giả lập bao nhiêu | `hardware/tables/so_sanh_iris.csv` | Sai số q, TVD, Gán đúng |
| Pipeline nào tốn ít tài nguyên hơn | `hardware/tables/tai_nguyen_iris.csv` | Shot, Mạch, Cổng 2 qubit, Độ sâu |
| Kết quả phân cụm trên máy thật | `hardware/tables/tron_thuat_toan.csv` | SSE / SSE k-Means, ARI với k-Means |
| Chip lúc đo tốt hay xấu | `hardware/tables/hieu_chuan.csv` | Lỗi đọc từng qubit, lỗi cz từng cặp |
| Mã lượt gửi và số giây máy chạy | `hardware/tables/job_da_gui.csv` | Mã job, QPU thật |
| Pipeline nào hơn pipeline gốc khi không nhiễu | `main/tables/compare.csv` | median, baseline_median, p_holm |
| Số liệu thô để tự vẽ | `hardware/step.csv`, `hardware/full.csv`, `main/runs.csv` | mỗi hàng là một cấu hình |

### Cách đọc

- **Sai số q** là RMSE giữa q̂ đo được và q đúng, trên mọi cặp bản ghi và tâm. Nên dùng cột này để xếp hạng pipeline, vì nó dựa trên 36 giá trị thay vì 12.
- **TVD** là khoảng cách giữa phân bố đo được và phân bố lý tưởng của mạch; 0 là trùng khớp.
- **Gán đúng** với 12 bản ghi thì mỗi bản ghi là 8,3 điểm phần trăm, nên chênh một, hai bản ghi chưa kết luận được gì. Cần chắc hơn thì tăng `--seeds`.

### Số liệu giả lập để đối chiếu

Trên FakeTuna17, pipeline gốc ra kết quả như ngẫu nhiên ở cả ba cấu trúc, còn các pipeline mạch ngắn giữ được tín hiệu, rõ nhất ở q1:1. Lý do là số cổng cz: ở q1:1, original dùng 205 cổng, A+B+C dùng 9, C:cap dùng 2.

Bảng dưới là sai số q từ lệnh `python hardware.py sim`; máy của bạn phải ra gần đúng các số này. Máy trả kết quả ngẫu nhiên có sai số 0,344; khi không nhiễu, mọi ô trong bảng đều dưới 0,035.

| Cấu trúc | original | C:cap | A+B+C | A+B+C+RM |
| --- | --- | --- | --- | --- |
| q1:1 | 0,338 | 0,051 | 0,079 | 0,060 |
| q1:k | 0,345 | 0,225 | 0,184 | 0,165 |
| qM:k | 0,340 | 0,253 | 0,284 | 0,278 |

Khi chạy trọn thuật toán trên 32 từ mã (bước 5), ARI với k-Means của A+B+C+E+RM là 0,94 khi không nhiễu và 0,59 trên FakeTuna17; của E là 0,65 và 0,11.

Chip IBM ít nhiễu hơn. Bảng dưới là trọn thuật toán trên 150 bản ghi IRIS ở q1:1, 256 shot mỗi cặp, chạy trên FakeKingston: A+B+C+RM khớp k-Means nhất, còn A đứng một mình thì hỏng vì nhiễu.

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
| `No matching distribution found` khi chạy `pip install` | Python không phải 3.12 hay 3.13 | Cài Python 3.13 rồi tạo lại `.venv` |
| `ModuleNotFoundError: No module named 'qiskit'` | Chưa kích hoạt môi trường ảo | Kích hoạt rồi chạy lại |
| `chưa cài thư viện Quantum Inspire` | Môi trường cài theo file yêu cầu khác | Chạy `pip install -r requirements-qi.txt` |
| `chưa đăng nhập Quantum Inspire`, `hết hạn đăng nhập` | Chưa đăng nhập, hoặc mã đăng nhập đã hết hạn | Chạy `python hardware.py login`, rồi chạy lại lệnh cũ |
| `Có thể tài khoản chưa được duyệt` | QuTech chưa cho tài khoản dùng máy này | Xem thông báo ở [compute.quantum-inspire.com](https://compute.quantum-inspire.com), hoặc viết cho support@quantum-inspire.com |
| `Tuna-17 đang ngoại tuyến` | Máy đang bảo trì | Chạy lại `check` sau vài giờ; lượt đã chạy xong vẫn lấy được |
| `đang chờ (máy đang hiệu chuẩn …)` | Máy tự hiệu chuẩn, hoặc người khác đang dùng | Chờ, hoặc Ctrl+C rồi chạy lại lệnh sau |
| `hàng đợi của tài khoản đang đầy` | Tài khoản đã có 5 lượt đang chờ | Chương trình tự chờ; nếu kéo dài thì xem các job cũ trên trang web |
| `mất kết nối với Quantum Inspire` | Đứt mạng, hoặc máy tính ngủ trong lúc chờ | Chạy lại đúng lệnh; lượt đã gửi không bị gửi lại |
| `mạch hỏng hai lần liên tiếp` | Máy báo lỗi cho cùng một mạch hai lần | Chạy lại lệnh sau vài giờ; phần đã đo vẫn được giữ |
| `hiệu chuẩn không thành công` | Lượt đo lỗi chip bị hỏng | Không phải làm gì: chương trình dùng sai số mặc định và đo lại sau 45 phút |

## 7. Máy IBM, khi truy cập được

Ngày 01/01/2027, trang IBM Quantum chặn truy cập từ Việt Nam, nên phần này chỉ dùng khi bạn được cấp quyền truy cập. Gói Open miễn phí cho tối đa 10 phút QPU trong 28 ngày gần nhất ([IBM](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview)); một bước gán mặc định cần khoảng 5,5 phút.

1. Ở [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com/), tạo instance gói Open ở vùng us-east, tạo API key và chép CRN của instance ([IBM](https://quantum.cloud.ibm.com/docs/en/guides/initialize-account)).
2. Gõ `python`, dán đoạn dưới đây với khoá và CRN của bạn, rồi gõ `exit()`. Chỉ làm một lần.

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="API_KEY", instance="CRN", overwrite=True)
```

Sau đó thêm tên máy vào các lệnh ở mục 4:

```bash
python hardware.py check --device ibm_kingston
python hardware.py sim --fake FakeKingston
python hardware.py real --device ibm_kingston
```

Lệnh `real` tự dừng trước khi vượt 540 giây QPU ước tính (`--max-seconds`). Khoá nằm ở dạng chữ thường trong `.qiskit/qiskit-ibm.json` thuộc thư mục cá nhân: đừng lưu trên máy dùng chung, và đừng đẩy lên GitHub.
