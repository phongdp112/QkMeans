"""Các hàm dùng chung (đo lường, thống kê, báo cáo).

Mã in tiếng Việt. Trên Windows, khi đổ kết quả vào file (python main.py ... > log.txt) Python dùng bảng mã cp1252 hoặc
cp1258 và báo UnicodeEncodeError; đoạn dưới chuyển đầu ra sang UTF-8. Mọi file chạy đều nạp gói này.
"""
import sys

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, 'reconfigure') and (getattr(_s, 'encoding', None) or '').lower().replace('-', '') != 'utf8':
        _s.reconfigure(encoding='utf-8', errors='replace')
