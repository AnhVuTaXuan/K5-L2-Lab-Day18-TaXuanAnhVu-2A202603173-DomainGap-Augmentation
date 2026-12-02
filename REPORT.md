# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603173
Link fork GitHub: https://github.com/AnhVuTaXuan/K5-L2L3-Lab-Day18-TaXuanAnhVu-2A202603173-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (Tesla T4 GPU, 14913 MiB)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả đối chiếu với nhãn gán sẵn từ lệnh `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh): tổng 103 `car`, 24 `person` (giữ nguyên 121, chỉnh 4, thêm 2, xóa 18).
- Tập `real_train` (30 ảnh): tổng 142 `car`, 17 `person` (giữ nguyên 140, chỉnh 4, thêm 15, xóa 33).

Lỗi phổ biến của YOLO26x khi gán nhãn sơ bộ là bỏ sót nhiều người đi bộ ở xa hoặc đứng trong vùng tối, gán nhầm người đang đi xe máy/xe đạp thành `person`, đồng thời gán thừa nắp capo/kính chắn gió ở mép dưới ảnh hoặc biển báo thành `car` (như các ảnh `r030`, `r031`, `r045`, `r053`, `r056`). Ví dụ ở ảnh `r058` (`real_train`), nhiều đối tượng `person` chưa được gán nhãn nên phải bổ sung thủ công; ở `r053`, một box bị gán nhầm thành `person` trên thân xe đã được chỉnh lại đúng lớp `car`. Trường hợp khó quyết định là ảnh `r029` (`test_real`), trong đó có nhiều xe ở xa mờ chỉ thấy một vài dấu hiệu nhận dạng (quyết định giữ lại các xe còn nhận diện được) và một người đang ngồi trên xe đạp đứng yên bên lề đường (quyết định bỏ qua theo đúng quy tắc không gán nhãn người đi xe đạp).

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.2 | 64.2 | 32.3 | 89.9 |
| synth_only | 30.8 | 38.0 | 23.5 | 95.5 |

Mô hình `synth_only` đạt 95.5 AP50 trên tập mô phỏng `test_synth` nhưng giảm mạnh xuống 30.8 AP50 trên tập thật `test_real` (chênh lệch domain gap lên tới 64.7 điểm AP50, với Recall chỉ đạt 25.2%). Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028` mô hình bỏ sót hàng loạt ô tô đỗ san sát bị che khuất một phần và cả chiếc bán tải trắng lớn ở góc phải dưới; ở `r011` bỏ sót xe tải trắng ở làn giữa và các vật thể ở xa; ở `r026` và `r032` bỏ sót người đi bộ đứng dưới bóng râm tối. Khác biệt lớn giữa hai miền là ảnh mô phỏng CARLA có ánh sáng phẳng, màu sắc đồng đều và ít nhiễu, trong khi ảnh đường thật có độ tương phản gắt, bóng cây che khuất phức tạp, đa dạng mẫu xe tải/bán tải và nhiều vật thể nhỏ ở xa.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

1. **`thu1` (`real: 1`, `synth.count: 200`, không augmentation)**:
   - *Giả thuyết*: Bổ sung 200 ảnh mô phỏng vào 30 ảnh thật (tổng 230 ảnh) giúp tăng độ đa dạng dữ liệu và cải thiện AP50 trên ảnh thật so với `real_only`.
   - *Kết quả*: AP50 thật tăng từ 48.2 lên 53.1 (+4.9 điểm), trong đó `car` tăng mạnh từ 64.2 lên 72.3, `person` tăng nhẹ lên 33.9, Precision tăng từ 65.7 lên 80.7, còn Recall đạt 52.8.
   - *Quyết định*: Việc trộn synthetic có ích rõ rệt; lượt sau giảm `synth.count` xuống 100 để kiểm tra tỉ lệ trộn phù hợp hơn.

2. **`thu2` (`real: 1`, `synth.count: 100`, không augmentation)**:
   - *Giả thuyết*: Giảm lượng ảnh mô phỏng từ 200 xuống 100 giúp mô hình ít bị kéo lệch sang miền CARLA hơn và có thể cải thiện khả năng tổng quát hóa trên ảnh thật.
   - *Kết quả*: AP50 thật đạt 49.4 (`car` 65.0, `person` 33.7, Recall 54.3, Precision 75.8), cao hơn `real_only` (+1.2 điểm) nhưng thấp hơn `thu1` (-3.7 điểm).
   - *Quyết định*: Giữ mức dữ liệu nhiều hơn (hoặc lọc chất lượng ảnh mô phỏng và tăng lặp ảnh thật) thay vì chỉ giảm số lượng ngẫu nhiên, đồng thời chuyển sang lọc bối cảnh synthetic và áp dụng augmentation.

3. **`thu3_filter` (`real: 3`, `synth.count: 100` lọc `night=0, rain=0, fog=0`)**:
   - *Giả thuyết*: Lọc 100 ảnh mô phỏng ban ngày, không mưa, không sương (trong tổng số 112 ảnh thỏa điều kiện ở `data/synth.csv`) kết hợp lặp `real: 3` (90 lượt ảnh thật) giúp cân bằng tỉ lệ thật/mô phỏng và loại bỏ nhiễu thời tiết khác xa tập ảnh thật.
   - *Kết quả*: AP50 thật đạt 52.4 (`car` 67.1, `person` 37.8), tăng +3.0 điểm so với `thu2` (cùng 100 ảnh synth), đặc biệt `Recall` tăng từ 54.3 lên 58.3.
   - *Quyết định*: Việc lọc bối cảnh ban ngày sạch và tăng lặp ảnh thật có ích rõ rệt cho `person` và `Recall`. Lượt sau giữ mức 200 ảnh synth như `thu1` nhưng bật augmentation đơn giản để đa dạng hóa dữ liệu.

4. **`thu4_simple` (`real: 2`, `synth.count: 200`, chỉ dùng augmentation đơn giản)**:
   - *Giả thuyết*: Kết hợp lật ngang (`fliplr: 0.5`), biến đổi màu (`hsv_h/s/v`), thu phóng/dịch chuyển (`scale: 0.3`, `translate: 0.1`) cùng biến đổi offline lên ảnh `synth` (`brightness`, `contrast`, `blur`, `noise`, `jpeg`) sẽ mô phỏng chất lượng camera thật và giảm overfitting vào đồ họa CARLA.
   - *Kết quả*: AP50 thật tăng lên 55.5 (+7.3 điểm so với `real_only`), trong đó `person` nhảy từ 33.9 (`thu1`) lên 42.3, `Recall` đạt 55.9 và `Precision` 74.0.
   - *Quyết định*: Augmentation đơn giản hiệu quả rõ rệt cho lớp `person`. Lượt tiếp theo thử augmentation nâng cao (`style: "fda"`, `paste_car`/`paste_person`, `mosaic`) để giải quyết vật thể nhỏ và domain gap màu sắc.

5. **`thu5_paste_mosaic` (`real: 2`, `synth.count: 200`, `mosaic: 0.8`, `paste_car: 4`, `paste_person: 3`, `iterations: 600`)**:
   - *Giả thuyết*: Bật ghép ảnh `mosaic` và dán thêm `car`/`person` cỡ nhỏ theo phối cảnh đường lên ảnh `synth` sẽ giúp mô hình nhận diện tốt hơn các vật thể nhỏ và bị che khuất.
   - *Kết quả*: AP50 thật đạt 54.9 (`car` tăng lên 69.2, `Recall` tăng lên 57.5, `person` đạt 40.5, `Precision` 73.7; `AP50 synth` đạt 100.0).
   - *Quyết định*: `Recall` và `car` được cải thiện nhưng `AP50 synth` chạm 100.0 cho thấy mô hình có xu hướng khớp quá sát dữ liệu simulator. Lượt sau thử đổi phong cách màu sang ảnh thật bằng `style: "fda"`.

6. **`thu6_style` (`real: 2`, `synth.count: 200`, `style: "fda"`, `mosaic: 0.8`, `iterations: 600`)**:
   - *Giả thuyết*: Dùng Fourier Domain Adaptation (`style: "fda"`) mượn phổ tần số thấp từ `real_train` sang `synth` để thu hẹp khoảng cách ánh sáng và màu sắc giữa CARLA và ảnh đường thật.
   - *Kết quả*: AP50 thật giảm xuống 50.7 (`car` 66.9, `person` 34.5, `Recall` 57.5, `Precision` 70.2).
   - *Quyết định*: Loại bỏ `fda` vì việc ghép phổ từ ảnh `real_train` ngẫu nhiên lên cả các ảnh `synth` đêm/mưa/sương gây nhiễu màu sắc; chuyển sang tăng độ phân giải `imgsz: 640`, lọc sạch ảnh ban ngày và mở khóa backbone (`freeze`).

7. **`thu7_640` (`real: 2`, `synth.count: 200`, aug đơn giản như `thu4_simple`, `imgsz: 640`, `iterations: 600`, `freeze: 10`)**:
   - *Giả thuyết*: Giữ nguyên công thức augmentation đơn giản hiệu quả nhất từ `thu4_simple`, nâng độ phân giải `imgsz` từ 480 lên 640 và tăng số bước lên 600 sẽ giúp mô hình nhìn rõ các xe và người đi bộ cỡ nhỏ ở xa.
   - *Kết quả*: AP50 thật tăng vọt lên **64.1** (+15.9 điểm so với `real_only`), trong đó `car` đạt 76.4, `person` nhảy lên 51.7, `Recall` đạt 70.1 và `Precision` đạt 72.4. Kiểm tra `results/thu7_640_augmented.jpg` và `results/thu7_640_batch.jpg` cho thấy các box vẫn bám sát vật thể, nhiễu/mờ/nén JPEG ở mức vừa phải giúp làm dịu độ sắc nét giả tạo của ảnh CARLA mà không làm mất nhận diện người đi bộ.
   - *Quyết định*: Đây là bước nhảy hiệu năng lớn nhất; thử tiếp mở khóa toàn bộ backbone (`freeze: 0`) kết hợp lọc 112 ảnh ban ngày sạch ở lượt sau để xem có tăng thêm không.

8. **`thu8_clean_unfreeze` (`real: 4`, `synth.count: 112` lọc `night=0, rain=0, fog=0`, `mosaic: 0.5`, `paste_person: 2`, `imgsz: 640`, `freeze: 0`, `iterations: 800`)**:
   - *Giả thuyết*: Lọc 112 ảnh ban ngày sạch kết hợp cân bằng `real: 4`, dán thêm `person`, và mở khóa toàn bộ backbone (`freeze: 0`) giúp mạng học đặc trưng miền đường thật sâu hơn.
   - *Kết quả*: AP50 thật chỉ đạt 57.8 (`car` 75.0, `person` 40.5, `Recall` 67.7, `Precision` 66.2), thấp hơn `thu7_640` 6.3 điểm.
   - *Quyết định*: Khi dữ liệu thật còn ít (30 ảnh gốc), mở khóa toàn bộ backbone (`freeze: 0`) làm mất đặc trưng tổng quát đã pretrained trên COCO và khiến Precision giảm mạnh (tăng dự đoán nhầm). Giữ `freeze: 10` và chọn **`thu7_640`** làm cấu hình cuối cùng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.2 | 64.2 | 32.3 | 54.3 | 65.7 | 89.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.8 | 38.0 | 23.5 | 25.2 | 76.2 | 95.5 |
| thu7_640 | 60+200+200 | 600 | 640 | 10 | 64.1 | 76.4 | 51.7 | 70.1 | 72.4 | 100.0 |
| thu8_clean_unfreeze | 120+112+142 | 800 | 640 | 0 | 57.8 | 75.0 | 40.5 | 67.7 | 66.2 | 99.7 |
| thu4_simple | 60+200+200 | 400 | 480 | 10 | 55.5 | 68.7 | 42.3 | 55.9 | 74.0 | 99.8 |
| thu5_paste_mosaic | 60+200+200 | 600 | 480 | 10 | 54.9 | 69.2 | 40.5 | 57.5 | 73.7 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.1 | 72.3 | 33.9 | 52.8 | 80.7 | 99.7 |
| thu3_filter | 90+100+0 | 400 | 480 | 10 | 52.4 | 67.1 | 37.8 | 58.3 | 71.8 | 99.8 |
| thu6_style | 60+200+200 | 600 | 480 | 10 | 50.7 | 66.9 | 34.5 | 57.5 | 70.2 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.4 | 65.0 | 33.7 | 54.3 | 75.8 | 99.8 |

Cấu hình đã chọn là **`thu7_640`**, đạt **64.1 AP50** trên tập thật (`car` 76.4, `person` 51.7, `Recall` 70.1, `Precision` 72.4), **cải thiện +15.9 điểm AP50** so với baseline `real_only` (48.2 AP50).

**Giới hạn của bằng chứng**: Toàn bộ 8 lượt thử nghiệm đều được so sánh và chọn lọc dựa trên cùng một tập `test_real` chỉ gồm 24 ảnh, nên quyết định chọn `thu7_640` có nguy cơ quá khớp gián tiếp (implicit overfitting) vào phân phối riêng của 24 ảnh này. Ngoài ra, tập `real_train` chỉ có 30 ảnh thật nên mức cải thiện thực tế trên tập chấm riêng (ẩn) có thể dao động vài điểm AP50 khi thay đổi `seed` hoặc bối cảnh đường phố mới.
