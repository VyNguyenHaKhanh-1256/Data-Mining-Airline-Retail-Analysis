# Khai phá dữ liệu hàng không và bán lẻ

**Nhóm 04 · AIS1503 · Đại học Thăng Long**

[Báo cáo PDF](Nhom04_BaoCao.pdf) · [Slide 3D](Nhom04_ThuyetTrinh.html) · [Notebook hàng không](Nhom04_BoA_HangKhong_final.ipynb) · [Notebook siêu thị](Nhom04_BoB_SieuThi_final.ipynb)

Một mô hình đạt độ chính xác gần **84%** vẫn có thể bỏ sót mọi chuyến bay trễ. Trong dữ liệu siêu thị, số dòng chỉ giảm **0,77%** sau khi làm sạch nhưng tổng giá trị bán hàng giảm **11,14%**. Hai kết quả này cho thấy vì sao cần kiểm tra cách đo lường trước khi dùng số liệu để ra quyết định.

Dự án sử dụng Python để phân tích hai bộ dữ liệu độc lập. Mỗi notebook trình bày quy trình từ kiểm tra dữ liệu, xây dựng đặc trưng và so sánh phương pháp đến đánh giá kết quả.

| | Hàng không Mỹ · 2015 | Giao dịch siêu thị · 2017 |
|---|---|---|
| Dữ liệu gốc | 1.753.248 bản ghi chuyến bay | 1.484.316 dòng giao dịch |
| Sau xử lý | 1.745.388 bản ghi | 1.472.920 dòng giao dịch |
| Đơn vị phân tích | Chuyến bay, sân bay theo ngày | Hộ gia đình, giỏ hàng |
| Bài toán | Dự báo trễ, phát hiện bất thường | Phân khúc khách hàng, gợi ý mua kèm |
| Phân tích mở rộng | Đảo chiều tỷ lệ trễ theo sân bay | Luật mua kèm riêng của nhóm VIP |

## Bộ A · Hàng không

### Dự báo chuyến bay đến trễ trước 24 giờ

Nhóm dùng 1.710.422 chuyến bay có nhãn hợp lệ. Một chuyến thuộc lớp trễ nếu đến muộn ít nhất 15 phút. Để mô phỏng thời điểm dự báo, nhóm loại các thông tin phát sinh trong và sau chuyến bay, huấn luyện trên tháng 1–8, chọn mô hình trên tháng 9 và đánh giá trên tháng 10–12.

| Mô hình | ROC-AUC tháng 9 | ROC-AUC quý IV | Average Precision quý IV |
|---|---:|---:|---:|
| Dự báo theo tỷ lệ nền | 0,5000 | 0,5000 | 0,1606 |
| Logistic Regression | 0,6357 | **0,5973** | **0,2084** |
| HistGradientBoosting | 0,6390 | 0,5888 | 0,2053 |
| LightGBM | **0,6392** | 0,5892 | 0,2059 |

Nhóm chọn **LightGBM** theo ROC-AUC tháng 9. Logistic Regression đạt kết quả cao hơn trên quý IV. Nếu luôn dự báo không trễ, độ chính xác đạt 83,94% nhưng bỏ sót cả 67.932 chuyến trễ trong quý này.

Với chi phí bỏ sót gấp ba lần cảnh báo nhầm, nhóm chọn ngưỡng **0,44** trên tập xác thực. Trên tập kiểm tra, 26,75% cảnh báo là đúng (precision), nhưng mô hình chỉ phát hiện 3,45% số chuyến trễ (recall). Chi phí giảm 614 đơn vị, khoảng 0,30% so với phương án không cảnh báo. Mức cải thiện còn nhỏ và cần đánh giá thêm trước khi triển khai.

![Chi phí theo ngưỡng cảnh báo và đường ROC](outputs/charts_A/A1_threshold_and_roc.png)

### Phát hiện ngày vận hành bất thường

Trong quý I, nhóm chuẩn hóa sáu chỉ số vận hành theo từng sân bay để so sánh mỗi ngày với mức thông thường tại chính sân bay đó. Isolation Forest xếp hạng các ngày bất thường tại 40 sân bay, còn Local Outlier Factor (LOF) giúp đối chiếu theo mật độ cục bộ.

Tại Chicago Midway (MDW) ngày 01/02/2015, **46 trong 50 chuyến** bị hủy. Cả 46 chuyến đều ghi mã nguyên nhân thời tiết. [Xem năm trường hợp nổi bật](outputs/A2_top5_anomalies_q1.csv).

### Nghịch lý Simpson và phạm vi so sánh

Trên toàn mạng, SkyWest (OO) có tỷ lệ trễ **18,67%**, thấp hơn US Airways (US) với **18,91%**. Tuy nhiên, OO có tỷ lệ trễ cao hơn tại **9 trong 10** sân bay chung đủ điều kiện. Phoenix (PHX) là ngoại lệ.

Khi chỉ gộp chuyến tại 10 sân bay này, tỷ lệ trễ xấp xỉ 21,50% với OO và 17,05% với US, tính từ bảng đã làm tròn trong notebook. Vì phạm vi quan sát thay đổi, kết quả cho thấy dấu hiệu đảo chiều kiểu Simpson, chưa chứng minh được đảo chiều hoàn toàn trên cùng tập chuyến. Để so sánh công bằng hơn, có thể dùng cùng trọng số sân bay cho hai hãng.

## Bộ B · Siêu thị

### Phân khúc khách hàng

Nhóm mô tả 2.463 hộ bằng số ngày từ lần mua gần nhất, số giỏ hàng, tổng chi tiêu (RFM) và tỷ trọng chi cho thực phẩm tươi. Sau khi so sánh K-Means, Ward và Gaussian Mixture, nhóm chọn K-Means với bốn cụm.

| Phân khúc | Số hộ | Tỷ trọng doanh thu | Đề xuất thử nghiệm |
|---|---:|---:|---|
| Khách hàng cốt lõi | 988 | 72,90% | Ưu đãi thành viên để giữ chân |
| Ưa chuộng thực phẩm tươi | 544 | 15,88% | Gói rau và thịt cuối tuần |
| Chi tiêu thấp hơn | 645 | 10,34% | Ưu đãi theo giá trị giỏ |
| Lâu chưa quay lại | 286 | 0,88% | Chiến dịch mời quay lại với chi phí thấp |

![So sánh hành vi mua sắm của bốn phân khúc](outputs/charts_B/B3_clusters_profile.png)

### Gợi ý mua kèm bằng FP-Growth

Trong **29.437 giỏ** có ít nhất hai danh mục ở quý IV, 248 giỏ có sữa công thức và 81 giỏ trong số đó có thêm thực phẩm trẻ nhỏ.

| Chỉ số | Kết quả | Cách đọc |
|---|---:|---|
| Support | 0,275% | Tỷ lệ giỏ chứa cả hai danh mục |
| Confidence | 32,66% | Tỷ lệ có thực phẩm trẻ nhỏ trong các giỏ có sữa công thức |
| Lift | 16,96 | Tỷ lệ trên cao gấp 16,96 lần mức nền trong tập giỏ phân tích |

Nhóm chạy lại FP-Growth trên 20.230 giỏ VIP. Với luật **bơ + đường → bột**, confidence đạt 35,48% ở nhóm VIP và 32,29% trong tập chung. Vì tập chung bao gồm cả VIP, cần so sánh thêm với nhóm ngoài VIP và thử nghiệm A/B để đo tác động của gợi ý đến doanh số.

## Chạy lại phân tích

Để đọc kết quả, mở báo cáo hoặc hai notebook ở đầu trang. Để trình chiếu, tải tệp `Nhom04_ThuyetTrinh.html` và mở bằng trình duyệt hỗ trợ WebGL.

Để chạy lại trên máy, cài Git và Python, sau đó thực hiện các lệnh sau tại thư mục muốn lưu dự án.

```bash
git clone https://github.com/VyNguyenHaKhanh-1256/Data-Mining-Airline-Retail-Analysis.git
cd Data-Mining-Airline-Retail-Analysis
python -m venv .venv
```

Kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên macOS/Linux.

```bash
python -m pip install jupyterlab numpy pandas matplotlib seaborn scikit-learn lightgbm mlxtend openpyxl
python -m jupyterlab
```

1. Giữ nguyên hai tệp `.csv.gz` ở thư mục gốc. Pandas đọc trực tiếp dữ liệu nén.
2. Mở từng notebook, chọn kernel của môi trường vừa tạo và chạy các ô từ trên xuống. Chạy lần lượt bộ A và bộ B để tránh ghi đồng thời vào nhật ký chung.
3. Đối chiếu kết quả trong `outputs/`. Sao lưu thư mục này trước khi chạy nếu muốn giữ nguyên bản kết quả đã nộp. Phiên bản thư viện có thể ảnh hưởng đến kết quả.

## Tài liệu đối chiếu

| Nội dung | Tệp |
|---|---|
| Nhật ký và ảnh hưởng của từng quyết định làm sạch | [Excel](outputs/Nhom04_NhatKy.xlsx) · [Bộ A](outputs/cai_gia_BoA.csv) · [Bộ B](outputs/cai_gia_BoB.csv) |
| Phân chia tập học, xác thực và kiểm tra | [Nhom04_TrainTest.csv](outputs/Nhom04_TrainTest.csv) |
| Kết quả tính toán | [Hàng không](outputs/summary_BoA.json) · [Siêu thị](outputs/summary_BoB.json) |
| Biểu đồ | [Bộ A](outputs/charts_A/) · [Bộ B](outputs/charts_B/) |
