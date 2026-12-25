# Selective Retrieval Reliance · Flickr30k

Có hai giai đoạn huấn luyện. Stage 1 là IFCap của `repro-02`, epoch 17. Stage 2 là một lần fine-tune trực tiếp với optimizer mới. Dùng [quy trình Molab](MOLAB.md) với `RUN_ID=srr-01` và `bash tools/molab.sh all flickr30k srr-01 --srr`. Cần đọc best.pt và comparison.json của repro-02. Không phụ thuộc vào CPUL. Nếu mất phiên, dùng lại cùng SHA, run ID và cờ --srr.

## Stage 2

- Train GPT-2 và mapping, gồm cả cross-attention. CLIP ViT-B/32 đóng băng. Chỉ dùng caption train, gộp bản trùng sau khi chuẩn hóa chữ hoa và khoảng trắng. Retrieval cosine từ query CLIP sau khi thêm Gaussian noise phương sai 0,016, loại hàng đích trước top-7. Dùng 5 caption đầu cho fusion và các danh từ được ít nhất 3 caption hỗ trợ cho hard prompt.
- CE teacher forcing trên toàn bộ batch 256. Chọn tối đa 64 mẫu đủ điều kiện, chia luân phiên hard và soft. Chọn một danh từ trong danh sách nhóm nghĩa, xuất hiện đúng trong text, đã được nhận diện là danh từ và khớp một token GPT-2 có dấu cách đầu. Chọn từ gây nhiễu cùng nhóm vắng mặt trong caption sau lọc từ và một số biến thể, ưu tiên từ có trong retrieval. Đây là nhãn yếu. Từ vắng trong một caption vẫn có thể đúng với ảnh.
- Giữ cùng query, cùng prefix đích, bỏ danh từ đích và từ nhiễu khỏi danh sách hard chung. Với nhánh hard, thêm một vị trí cuối chứa từ đích, “something” hoặc từ nhiễu. Giữ soft giống nhau. Với nhánh soft, giữ hard giống nhau, thay slot retrieval thứ 5 bằng feature CLIP của một câu mẫu mô tả từ đích, một vật chung chung hoặc từ nhiễu. Đây là can thiệp cục bộ, các vị trí retrieval còn lại có thể vẫn chứa từ đích.
- Tắt dropout khi so sánh ba ngữ cảnh, gradient vẫn hoạt động. S+, S0, S− là log xác suất đúng token mục tiêu. Đóng gradient S0 trong hai hinge loss để tránh giảm điểm trung tính. Loss tổng là `CE + 0.1 × (relu(0.2 + S0 − S+) + relu(S0 − S− − 0.1))`, lấy trung bình riêng cho các mẫu đủ điều kiện. Nếu không có mẫu hợp lệ, batch chỉ dùng CE.
- AdamW, learning rate GPT-2 1e-6 và mapping 5e-6, 5 epoch, warmup 5% rồi cosine, seed 30, BF16 trên CUDA nếu hỗ trợ. Mỗi epoch lưu checkpoint, optimizer và RNG. Khối lệnh chạy thử một batch trước rồi mới train. Smoke batch không được giữ lại.

## Đánh giá

Chọn best trên 1.014 ảnh validation bằng CIDEr, sau đó chấm test chuẩn cho checkpoint thắng trên 1.000 ảnh bằng fast evaluation và greedy decoding IFCap. So sánh với CIDEr 63 của repro-02 trong comparison.json. Lưu đầy đủ trọng số inference trong best.pt.

Sau đó chạy phép thử riêng trên tối đa 128 ảnh validation đủ điều kiện theo thứ tự ID. Chọn danh từ xuất hiện trong ít nhất 2 reference và từ nhiễu vắng trong tất cả reference theo bộ lọc từ. Dùng reference để chủ động can thiệp trong phép thử này, tuyệt đối không dùng để tạo prompt test chuẩn hoặc chọn checkpoint. Cả hai checkpoint được thử trên cùng bộ ba ngữ cảnh cho từng nhánh. Lưu các caption trong validation-stress.json, tỷ lệ trong comparison.json.

| Chỉ số | Diễn giải | Mong muốn |
|---|---|---|
| neutral_target | Tỷ lệ nhắc đúng từ đích ở ngữ cảnh trung tính | Cao |
| support_gain | Tăng tỷ lệ nhắc từ đích khi thêm hỗ trợ so với trung tính | Cao khi neutral_target tương đương |
| target_drop | Mức giảm tỷ lệ nhắc từ đích khi thêm nhiễu so với trung tính | Thấp |
| distractor_adoption | Tỷ lệ nhắc từ nhiễu trong điều kiện có nhiễu | Thấp |
| excess_adoption | Mức tăng nhắc từ nhiễu so với trung tính | Thấp |

Các tỷ lệ dùng so khớp từ và biến thể đơn giản. Đây là độ nhạy trước nhiễu tổng hợp, không phải tỷ lệ hallucination đã xác minh bằng ảnh. Không suy ra hiệu quả riêng của loss từ so sánh với repro-02 vì lịch fine-tune và retrieval train cũng thay đổi. Một đối chứng CE cùng lịch cần thiết trước khi kết luận nhân quả.
