# CPUL Joint trên Flickr30k

Mục tiêu của `cpul-joint-01` là kiểm tra liệu học đồng thời cách sinh caption và cách dùng entity có giúp cải thiện CIDEr so với IFCap. Đây là một run riêng. Điểm tham chiếu của `repro-02` là 63,0000 và của `cpul-01` là 60,2346 trên 1.000 ảnh test.

## Khởi tạo và dữ liệu

Dùng [launcher Molab](MOLAB.md) với `DS=flickr30k`, `RUN_ID=cpul-joint-01` và dòng cuối `bash tools/molab.sh all "$DS" "$RUN_ID" --joint`. Dùng lại cùng SHA và ID để tiếp tục. Cần đọc hai thư mục cũ trong `KLTNRUNS/ifcap/runs/flickr30k/`.

- `repro-02/best.pt` cung cấp GPT-2, mapping network, cross-attention và soft prompt đã học tại epoch 17.
- `cpul-01/best.pt` cung cấp MLP hai đầu ra tại epoch 4. Chín phần nhãn và feature trong `labels.json` cung cấp 144.369 mẫu cho loss phụ. Các checksum đã được cố định trong code. Hai file `comparison.json` của run cũ dùng cho báo cáo cuối.
- Student có optimizer mới. Toàn bộ GPT-2, mapping, cross-attention và MLP được cập nhật. CLIP ViT-B/32 đóng băng. Dữ liệu huấn luyện chỉ gồm văn bản. Ảnh chỉ xuất hiện ở validation và test qua feature có sẵn.

## Cách tính một bước

1. Chuẩn hóa chữ hoa và khoảng trắng để gộp bản sao trước khi tạo ngân hàng 144.481 caption train. Thêm Gaussian noise phương sai 0,016 vào feature CLIP chuẩn hóa. Lấy 7 hàng gần nhất theo cosine của query này sau khi loại chính hàng đích. Dùng 5 hàng đầu cho soft prompt. Retrieval được tính lại theo batch trên GPU từ feature có sẵn, không chạy lại CLIP trên ảnh.
2. Giữ các vị trí danh từ của IFCap trong hard prompt. Lúc train, danh từ cần có mặt trong ít nhất 3 trên 7 caption để có vị trí riêng. Lúc đánh giá dùng đúng danh sách IFCap với ngưỡng 3, bao gồm quy ước đếm của file retrieval gốc.
3. MLP dự đoán utility `U` cho từng danh từ trong cả 7 caption. Với mỗi danh từ, lấy trung bình embedding GPT-2 của các token con. Tính trọng số bằng softmax trên `U / 0,10 + log(số caption hỗ trợ)`, thêm ứng viên trung tính “something” có logit 0. Gọi tổng có trọng số là `v`.
4. Với từng token của danh từ có vị trí riêng, trộn embedding gốc `h` thành `(1 − a) h + a v`, với `a = 0,30 sigmoid(−U / 0,10)`. Tỷ trọng embedding gốc luôn ít nhất 70%. Nếu không có vị trí danh từ, dùng “something” với `a = 0,15`. Không trộn token thuộc khuôn câu, dấu câu hay caption đích. Các danh từ ít gặp vẫn ảnh hưởng qua `v`. Thành phần học được điều chỉnh embedding, không thay đổi số vị trí danh từ.
5. Tính cross-entropy teacher forcing trên đúng token caption. Cùng một hàm tạo đầu vào cho train và inference. Gradient từ caption loss đi qua cả hệ số trộn và softmax về MLP. Loss phụ lấy mẫu độc lập từ cặp feature và nhãn U, I được tính với IFCap đóng băng ở lần trước. Chúng không được ghép theo chỉ số với batch caption mới.

Loss tổng là `CE + 0,01 × [SmoothL1(10Û, 10U) + 0,5 × SmoothL1(10Î, 10I)]`. Giữ hệ số nhân 10 của CPUL-01, giảm trọng số bên ngoài để hạn chế loss phụ lấn át gradient caption. I là mục tiêu phụ trên biểu diễn chung. Không cập nhật nhãn teacher theo student.

## Lịch chạy và kiểm tra

- 10 epoch, batch 256, seed 30, AdamW với weight decay 0,01, warmup 5% rồi cosine. Learning rate cực đại lần lượt là 2e-6 cho GPT-2, 1e-5 cho mapping và 1e-4 cho MLP. Dùng BF16 nếu GPU hỗ trợ. Giới hạn norm gradient ở 1.
- Smoke batch kiểm tra riêng gradient của caption loss trên 4 nhánh, sau đó chạy một bước optimizer và bỏ trọng số thử. Dòng `Caption-only gradient norms` phải có bốn giá trị hữu hạn, khác 0.
- Tự chấm fast evaluation sau mỗi epoch. Chọn best bằng CIDEr của 1.014 ảnh validation rồi chỉ chấm test cho epoch thắng. Lưu model đầy đủ cho inference trong `best.pt`, kể cả bảng vector CLIP danh từ cố định. Mỗi `epoch-*.pt` có thêm trạng thái optimizer, scheduler và RNG để resume. Dự trù khoảng 22 GB Drive cho run mới.
- `comparison.json` chứa điểm test, `delta_vs_repro_02` và `delta_vs_cpul_01`. Trong JSON dự đoán, `detected_objects` là danh từ có vị trí riêng. Trường `joint` ghi trọng số trong tổng hỗn hợp và hệ số trộn của từng ứng viên. Chỉ các vị trí thực sự có mặt trong prompt mới dùng hệ số trộn. Phần trọng số còn lại thuộc ứng viên trung tính.

Đây là so sánh cả quy trình, gồm fine-tuning thêm, thay đổi retrieval train và cách dùng entity. Chưa thể quy toàn bộ thay đổi điểm cho riêng cơ chế trộn nếu chưa có đối chứng fine-tune cùng lịch.
