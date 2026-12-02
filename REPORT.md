# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603156
Link fork GitHub: https://github.com/Nhungvu439/K5-L2L3-Lab-Day18-VuThiNhung-2A202603156-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab - GPU NVIDIA T4 (device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `labels` sau khi rà nhãn thủ công hai tập ảnh thật như sau:
- Tập `test_real` (24 ảnh): còn **101 `car`** và **24 `person`**; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 123, chỉnh 1, thêm 1, xóa 19**.
- Tập `real_train` (30 ảnh): còn **140 `car`** và **11 `person`**; so với nhãn gán sẵn: **giữ nguyên 149, chỉnh 0, thêm 2, xóa 28**.

Các lỗi phổ biến của nhãn gán sẵn gồm: (1) gán nhầm người đang đi xe đạp thành `person`, điển hình ở ảnh `r011.jpg` có hai người đạp xe bên lề phải cần xóa bỏ; (2) nhận diện nhầm phần mũi xe / phản chiếu kính chắn gió của chính xe gắn camera ở sát mép dưới ảnh thành `car` (như trong `r019.jpg`, `r030.jpg`, `r060.jpg`), đồng thời bỏ sót phương tiện nhỏ ở xa (như chiếc SUV tối màu phía trước trong ảnh `r060.jpg` đã được vẽ bổ sung, hay khung xe ở `r012.jpg` và `r027.jpg` cần kéo lại cho sát phần nhìn thấy). Trường hợp khó quyết định nhất là các người đi bộ và ô tô ở rất xa khu vực ngã tư hoặc bị che khuất sát ngưỡng kích thước tối thiểu 12×12 pixel (ví dụ nhóm vật thể nhỏ cạnh xe tải trắng ở `r011.jpg` hoặc mép trái ảnh `r014.jpg`), đòi hỏi phải phóng to kiểm tra kỹ diện tích hiển thị thực tế trước khi quyết định giữ hay xóa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.8 | 63.3 | 20.4 | 76.2 |
| synth_only | 32.7 | 39.5 | 25.9 | 95.5 |

Mô hình `synth_only` đạt AP50 tới `95.5` trên tập `test_synth` nhưng sụt giảm mạnh xuống `32.7` trên tập `test_real` (chênh lệch domain gap lên tới `62.8` điểm AP50, Recall trên ảnh thật chỉ đạt `27.2%`). Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót toàn bộ hàng xe đỗ hai bên đường, người đi bộ sang đường và cả chiếc xe bán tải trắng cỡ lớn ngay tiền cảnh; còn ở ảnh `r011.jpg`, mô hình chỉ nhận ra chiếc sedan gần nhất nhưng bỏ sót chiếc xe tải thùng trắng (Penske) và người đi bộ phía xa. Sự suy giảm này xuất phát từ khác biệt miền dữ liệu rõ rệt: ảnh mô phỏng CARLA có bề mặt đồ họa 3D trơn sạch, ít kiểu dáng xe và nửa tập dữ liệu là cảnh ban đêm/sương mù, trong khi ảnh đường thật chụp ban ngày qua kính chắn gió có bóng phản chiếu, ngược sáng xen lẫn bóng râm tán cây phức tạp, chủng loại xe ngoài đời đa dạng hơn nhiều và mức độ che khuất giữa các xe đỗ cao hơn hẳn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm được tiến hành tuần tự qua 5 cấu hình (`thu1` đến `thu5`):

- **`thu1` (30 thật + 200 synth ngẫu nhiên, không augmentation):** Giả thuyết rằng trộn thêm 200 ảnh mô phỏng vào 30 ảnh thật (`real: 1`) sẽ bù đắp sự thiếu hụt mẫu `person` (chỉ có 11 box trong `real_train`). Kết quả AP50 thật tăng từ `41.8` lên `52.9` (`car`: `69.7`, `person`: `36.0`). Quyết định tiếp theo là thử giảm số ảnh mô phỏng để đánh giá tác động của tỉ lệ ảnh thật trong mỗi batch.
- **`thu2` (30 thật + 100 synth ngẫu nhiên, không augmentation):** Chỉ đổi một yếu tố `synth.count` từ `200` xuống `100`. Kết quả AP50 thật giảm xuống `49.0` (`person` giảm còn `29.7`) do độ đa dạng mẫu người đi bộ giảm khi chưa dùng biến đổi ảnh. Từ đó quyết định giữ mức 100 ảnh synth và bật riêng augmentation đơn giản ở lượt kế tiếp.
- **`thu3` (30 thật + 100 synth + chỉ dùng augmentation đơn giản online):** Bật `fliplr: 0.5`, biến đổi màu `hsv_h/s/v`, `translate: 0.1` và `scale: 0.3` để chống học vẹt trên tập nhỏ. Kết quả AP50 thật tăng mạnh từ `49.0` lên `56.0` (+7.0 điểm so với `thu2`, riêng `person` vọt lên `44.7`). Kiểm tra `results/thu3_batch.jpg` cho thấy vật thể và khung bao sau dịch chuyển, co giãn vẫn chuẩn xác, nhưng trong batch còn lẫn nhiều ảnh CARLA ban đêm tối đen (`train-s-01-0056.jpg`, `train-s-01-0030.jpg`) không khớp với ảnh thật ban ngày. Vì vậy ở lượt sau tôi quyết định lọc chỉ lấy ảnh synthetic ban ngày và không sương mù (`night: 0, fog: 0` từ 224 ảnh hợp lệ trong `synth.csv`).
- **`thu4` (90 lượt thật + 100 synth ban ngày + 100 ảnh offline FDA và dán `person`):** Lặp ảnh thật `real: 3`, lọc 100 ảnh synth `night: 0, fog: 0` và áp dụng augmentation nâng cao offline (`copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_person: 2`, `brightness/contrast: 0.15`) nhằm chuyển màu từ ảnh train thật sang ảnh giả lập và tăng mẫu `person`. Tuy nhiên AP50 thật chỉ đạt `49.4` (Precision tụt xuống `70.6%`). Đối chiếu `results/thu4_augmented.jpg` giải thích rõ nguyên nhân: phép FDA tạo quầng sáng và ám màu xanh-vàng loang lổ trên mặt đường và bầu trời, đồng thời `paste_person` dán người đi bộ kích thước rất nhỏ đè ngay trước thân xe buýt CARLA cỡ lớn ở gần (do xe buýt không gán nhãn nên không bị bộ lọc chồng lấp loại trừ), gây sai lệch ngữ cảnh hình học. Quyết định tiếp theo là bỏ offline FDA/paste, giữ bộ lọc synth ban ngày và chuyển sang ghép ảnh `mosaic` nâng cao kết hợp nâng độ phân giải.
- **`thu5` (120 lượt thật + 120 synth ban ngày + online Mosaic nâng cao + `imgsz: 640`, `freeze: 6`, `800` bước):** Cân bằng tỷ lệ 1:1 giữa 120 lượt ảnh thật (`real: 4`) và 120 ảnh synth đã lọc (`night: 0, fog: 0`), kết hợp augmentation đơn giản với `mosaic: 0.7`, mở thêm các tầng giữa của backbone (`freeze: 6`), tăng lên `800` bước và nâng `imgsz` lên `640` để nhận diện vật thể nhỏ ở xa tốt hơn. Kết quả đạt đỉnh **`65.7` AP50 thật** (`car`: `79.4`, `person`: `52.0`, Precision: `82.8%`). Soát `results/thu5_batch.jpg` thấy các khung ghép 4 ảnh (`r059.jpg`, `r045.jpg`, `m088.jpg`) bảo toàn rõ chi tiết xe thật cỡ nhỏ phía xa lẫn người đi bộ, các box `0` và `1` bám khít vật thể.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.8 | 63.3 | 20.4 | 51.2 | 69.6 | 76.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.7 | 39.5 | 25.9 | 27.2 | 81.0 | 95.5 |
| thu5 | 120+120+0 | 800 | 640 | 6 | 65.7 | 79.4 | 52.0 | 61.6 | 82.8 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.0 | 67.2 | 44.7 | 59.2 | 74.0 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.9 | 69.7 | 36.0 | 56.0 | 76.9 | 99.8 |
| thu4 | 90+100+100 | 600 | 480 | 10 | 49.4 | 68.1 | 30.8 | 57.6 | 70.6 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.0 | 68.3 | 29.7 | 56.0 | 76.9 | 97.7 |

Cấu hình được chọn là **`thu5`**, đạt **65.7 điểm AP50** trên tập `test_real`, cải thiện **+23.9 điểm AP50** so với baseline `real_only` (`41.8` lên `65.7`; trong đó lớp `car` tăng `+16.1` điểm từ `63.3` lên `79.4` và lớp `person` tăng `+31.6` điểm từ `20.4` lên `52.0`), đồng thời nâng cao cả Recall (`51.2%` lên `61.6%`) lẫn Precision (`69.6%` lên `82.8%`). Kết quả chứng minh việc lọc bỏ ảnh mô phỏng lệch điều kiện ánh sáng (`night: 0, fog: 0`), cân bằng tỷ lệ thật - giả lập, kết hợp ghép ảnh `mosaic` với độ phân giải `imgsz: 640` giúp thu hẹp đáng kể domain gap.

Tuy nhiên, việc so sánh và chọn cấu hình lặp lại nhiều lượt trên cùng một tập `test_real` chỉ gồm 24 ảnh (101 `car` và vỏn vẹn 24 `person`) có giới hạn rõ ràng về mặt bằng chứng thống kê: cỡ mẫu nhỏ khiến phương sai điểm số lớn (chỉ vài dự đoán `person` thay đổi đã làm dịch chuyển vài điểm AP50), đồng thời dễ phát sinh thiên lệch chọn lọc (selection bias / overfitting siêu tham số lên chính tập đánh giá), nên mức tăng thực tế trên tập chấm độc lập hoặc trong điều kiện thời tiết, ban đêm khác có thể thấp hơn con số `+23.9` điểm này.
