# TTNT

## Nhóm 5 · Phát hiện và đếm rác tái chế bằng YOLO11

Ba lớp theo thứ tự ID: `0 plastic`, `1 metal`, `2 paper_cardboard`. Dùng notebook Colab để so sánh YOLO11n và YOLO11s, rồi đánh giá số lượt qua vạch bằng ByteTrack.

### Bắt đầu

1. Ghi mã buổi và danh sách vật trong nhật ký. Xem [quy tắc gán nhãn](docs/gan-nhan.md) trước khi chụp thử.
2. Dùng mã ổn định cho từng vật thật: `P001` (nhựa), `M001` (kim loại), `C001` (carton). Khi chụp lại cùng vật, dùng lại ID. Với chai thủy tinh hoặc vật ngoài phạm vi cần theo dõi, dùng mã `B001`, `B002` rồi xác nhận ảnh nền lúc gán nhãn.
3. Đặt tên ảnh một vật là `S03_P012_004.jpg`. Dùng `S03_MULTI_005.jpg` cho ảnh nhiều vật và ghi **mọi** mã vật trong tab Ảnh, cách nhau bằng dấu phẩy. Dùng `S03_BG_006.jpg` cho ảnh nền và ghi mã vật ngoài phạm vi nếu có. ID buổi và số thứ tự cùng nhận diện ảnh trong buổi. Tệp nhãn có cùng tên gốc với ảnh.

### Thư mục

- `raw/` chứa ảnh gốc theo buổi, ví dụ `raw/S03/`.
- `labels/` chứa nhãn đang làm, có thể xếp theo buổi tương ứng.
- `videos/` chứa clip xác thực và video kiểm thử. Ghi clip xác thực là `VVAL`, ba phiên kiểm thử là `V01`, `V02`, `V03`.
- [Notebook Colab](notebooks/Nhom_5_YOLO11_Colab.ipynb) nằm trong `notebooks/`. [Cấu hình dữ liệu](configs/data.yaml) nằm trong `configs/`.
- Khi xuất dữ liệu để huấn luyện, tạo cặp `images/train` và `labels/train` cùng các cặp tương ứng cho `val` và `test`. Đặt `data.yaml` ở gốc dataset để notebook đọc tại `/content/rac/data.yaml`.

Lưu ảnh, nhãn, video, trọng số và nhật ký điền tên thành viên trong Drive nhóm. Git lưu mã và cấu hình để tái lập thí nghiệm. Lưu ảnh gốc riêng với nhãn đã rà soát.

### Kiểm tra trước khi huấn luyện

- Sau khi xuất dữ liệu, chạy `python tools/check_yolo.py duong-dan-dataset` để kiểm tra nhãn, đếm số khung và phát hiện ảnh trùng byte, mã buổi hoặc mã vật trong tên ảnh một vật bị trùng giữa các tập. Tạo tệp nhãn rỗng cho ảnh nền đã rà. Với ảnh nhiều vật và ảnh nền có mẫu ngoài phạm vi, đối chiếu danh sách mã trong nhật ký.
- Nhắm tới khoảng 600 ảnh. Gán tập theo cả buổi và vật, khoảng 70/15/15. Nối các buổi có chung vật và đưa toàn bộ cụm vào một tập. Phủ nhiều vật thật trong mỗi lớp, với ít nhất 30 khung mỗi lớp trên test. Chỉ dùng ảnh TACO đã kiểm tra lớp và quyền sử dụng khi cần bổ sung train.
- Giữ clip xác thực riêng với V01–V03. Dùng phiên quay và vật kiểm thử độc lập với train/val. Mỗi video kiểm thử có ít nhất 10 lượt chuẩn mỗi lớp. Ghi lượt thủ công trước khi xem dự đoán.
- Chạy thử Colab bằng một phần train/val. Giữ cấu hình chung cho sáu lượt chính: `epochs=100`, `patience=25`, `imgsz=640`, `batch=8` và seed 42, 43, 44. Lưu phiên bản thư viện, GPU, `results.csv` và `best.pt`. Sau khi khóa mô hình và quy tắc đánh giá trên val, chấm các lượt đã định trên test. Trọng số đại diện mỗi cỡ là lượt gần trung vị mAP trên val nhất, hòa thì lấy seed nhỏ hơn.
- Dùng clip xác thực để khóa tọa độ vạch, chiều IN, ngưỡng và YAML ByteTrack. Dùng chung cấu hình khi đo FPS hai cỡ. Với mô hình chọn để đếm, đối chiếu theo từng lớp và từng video. Mốc của báo cáo là sai lệch tối đa 1 lượt mỗi cặp lớp–video.

[Định dạng dữ liệu YOLO](https://docs.ultralytics.com/datasets/detect/) · [Cấu hình huấn luyện](https://docs.ultralytics.com/modes/train/) · [Nguồn TACO](https://github.com/pedropro/TACO)
