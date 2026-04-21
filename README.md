## 📊 Thông tin mô hình module 1 – Phân tích cảm xúc & Hate Speech
- **Base Model:** PhoBERT-base (VinAI)
- **Architecture:** Multi-task Learning (Emotion Recognition & Hate Speech Detection)
- **Best Accuracy (Avg):** **71.46%** (trên tập validation)
- **Trạng thái:** Đã tối ưu hóa hàm Clean để giữ nguyên sắc thái từ lóng và icon.

### Chi tiết kết quả module 1 (Ver 1.9.3 – bản cuối cùng)

| Task               | Accuracy | F1 (weighted) | Số lớp |
|--------------------|----------|---------------|--------|
| **Emotion**        | 64%      | 64%           | 7      |
| **Hate Speech**    | 79%      | 79%           | 3      |
| **Trung bình**     | **71.5%**| –             | –      |

**Phân bố lớp Emotion (trên test):**
- Enjoyment: 0.73 F1, Sadness: 0.67, Fear: 0.73, Disgust: 0.58, Anger: 0.43, Surprise: 0.68, Other: 0.55.

**Phân bố lớp Hate Speech (trên test):**
- Clean: 0.86 F1, Offensive: 0.72, Hate: 0.78.

**Kỹ thuật được sử dụng:**
- Differential learning rate (backbone 2e-5, heads 1e-4).
- Label smoothing (0.1) và class weighting cho emotion.
- Linear schedule with warmup (10% warmup).
- Early stopping dựa trên emotion accuracy.
- Tokenize trước toàn bộ dataset để tăng tốc.

---

## 📊 Thông tin mô hình module 2 – Dự đoán bệnh tâm lý từ văn bản tự do (Multi-label, top‑k)
- **Base Model:** PhoBERT-base (VinAI)
- **Architecture:** Multi-label classification với 58 nhãn (57 bệnh phổ biến + “Khác”).
- **Output:** Danh sách top‑k bệnh kèm xác suất (mặc định k=5).
- **Trạng thái:** Đã huấn luyện thành công, sẵn sàng tích hợp.

### Chi tiết kết quả module 2 (sau 4 epochs)

| Chỉ số           | Giá trị đạt được |
|------------------|------------------|
| **Top‑1 Accuracy** | 62.08%           |
| **Top‑5 Accuracy** | **88.91%**       |
| **Top‑10 Accuracy**| 95.14%           |
| **F1‑micro (ngưỡng 0.5)** | 35.25%    |
| **F1‑macro**      | 33.55%           |

**Nhận xét:** Với top‑5 đạt gần 89%, mô hình có thể gợi ý chính xác bệnh trong 5 lựa chọn đầu tiên cho phần lớn trường hợp, rất hữu ích trong thực tế.

### Kỹ thuật sử dụng
- **Differential learning rate:** Backbone 2e-5, head 5e-4.
- **Cân bằng dữ liệu:** Sử dụng `pos_weight` trong BCEWithLogitsLoss dựa trên tần suất lớp.
- **Gradient clipping:** max_norm = 1.0.
- **Early stopping:** Patience = 5 (theo F1 micro).
- **Đánh giá:** Top‑k accuracy (k=1,5,10,20) và F1 micro/macro.

---

## 🛠 Cách thiết lập nhanh
Để tiết kiệm thời gian, đã viết sẵn script tự động:
> **LƯU Ý:** thư viện này chỉ hoạt động ở Py 3.12 nên hãy chuyển về 3.12 trước khi chạy nhé

1. Click đúp vào file `setup_env.bat`. Script sẽ tự động:
   - Tạo môi trường ảo `venv`.
   - Cài đặt toàn bộ thư viện cần thiết (`torch`, `transformers`, `emoji`,...).
2. Sau khi cài xong, click đúp file `run_demo_module1.bat` hoặc `run_demo_module2.bat` để kiểm tra kết quả dự đoán của model.

## 📝 Ghi chú triển khai
- Module 1 trả về cảm xúc (7 lớp) và mức độ hate speech (3 lớp).
- Module 2 trả về danh sách top‑k bệnh (mặc định k=5) cùng xác suất tương ứng.
- Cả hai module đều có thể chạy offline, không cần kết nối Internet sau khi tải model.

---
