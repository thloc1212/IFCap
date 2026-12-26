# Selective Retrieval Reliance · Flickr30k

Chạy một giai đoạn với `bash tools/molab.sh all flickr30k srr-1stage-02 --srr` theo [hướng dẫn Molab](MOLAB.md). GPT-2 dùng trọng số pretrained, mapping khởi tạo ngẫu nhiên, CLIP đóng băng. CE và SRR được bật từ batch đầu. Chỉ resume từ checkpoint của chính run này. Run hai giai đoạn cũ dùng lại SHA ban đầu.

Để thay thế run cũ trong cùng phiên Molab, thoát tail bằng Ctrl+C rồi chạy `python3 tools/stop_srr.py srr-1stage-01` trước lệnh trên. Script chỉ gửi SIGTERM cho nhóm tiến trình SRR được chỉ định trong workspace IFCap và kiểm tra trạng thái trước khi trả về. Dùng cùng lệnh khi run cũ đã dừng cũng được. Giữ nguyên dữ liệu và checkpoint cũ trên Drive. Không dùng checkpoint từ run cũ để khởi tạo run mới.

## Huấn luyện

- Train GPT-2 và mapping, gồm cả cross-attention. CLIP ViT-B/32 đóng băng. Chỉ dùng caption train, gộp bản trùng sau khi chuẩn hóa chữ hoa và khoảng trắng. Retrieval cosine từ query CLIP sau khi thêm Gaussian noise phương sai 0,016, loại hàng đích trước top-7. Dùng 5 caption đầu cho fusion và các danh từ được ít nhất 3 caption hỗ trợ cho hard prompt.
- CE teacher forcing trên toàn bộ batch 256. Chọn tối đa 64 mẫu đủ điều kiện, chia luân phiên hard và soft. Chọn một danh từ trong danh sách nhóm nghĩa, xuất hiện đúng trong text, đã được nhận diện là danh từ và khớp một token GPT-2 có dấu cách đầu. Chọn từ gây nhiễu cùng nhóm vắng mặt trong caption sau lọc từ và một số biến thể, ưu tiên từ có trong retrieval. Đây là nhãn yếu. Từ vắng trong một caption vẫn có thể đúng với ảnh.
- Giữ cùng query, cùng prefix đích, bỏ danh từ đích và từ nhiễu khỏi danh sách hard chung. Với nhánh hard, thêm một vị trí cuối chứa từ đích, “something” hoặc từ nhiễu. Giữ soft giống nhau. Với nhánh soft, giữ hard giống nhau, thay slot retrieval thứ 5 bằng feature CLIP của một câu mẫu mô tả từ đích, một vật chung chung hoặc từ nhiễu. Đây là can thiệp cục bộ, các vị trí retrieval còn lại có thể vẫn chứa từ đích.
- CE cập nhật GPT-2 và mapping. Khi so sánh ba ngữ cảnh, tắt dropout và giữ cố định trọng số GPT-2, kể cả lớp embedding và đầu ra dùng chung trọng số. Gradient từ SRR truyền qua GPT-2 về mapping. Sau đó khôi phục trạng thái train và cập nhật một lần mỗi batch. S+, S0, S− là log xác suất đúng token mục tiêu. Đóng gradient S0 trong hai hinge loss để tránh giảm điểm trung tính. Loss tổng là `CE + 0.01 × (relu(0.2 + S0 − S+) + relu(S0 − S− − 0.1))`, lấy trung bình riêng cho các mẫu đủ điều kiện. Nếu không có mẫu hợp lệ, batch chỉ dùng CE.
- AdamW, learning rate GPT-2 2e-5 và mapping 2e-5, 20 epoch, warmup 5% rồi cosine, seed 30, BF16 trên CUDA nếu hỗ trợ. Mỗi epoch lưu checkpoint, optimizer và RNG. Khối lệnh chạy thử một batch trước rồi mới train. Smoke batch không được giữ lại.

## Đánh giá

Sau mỗi epoch, log và `best.json` ghi số caption có một từ xuất hiện ít nhất 5 lần (`repeat5`) và số caption lặp duy nhất một từ từ hai lần trở lên (`single_word_loop`). Đếm theo khoảng trắng, giữ nguyên dấu câu và chữ hoa. Các thống kê này chỉ giúp phát hiện lỗi lặp từ.

Chọn best trên 1.014 ảnh validation bằng CIDEr, sau đó chấm test chuẩn cho checkpoint thắng trên 1.000 ảnh bằng fast evaluation và greedy decoding IFCap. Điểm test của repro-02 epoch 17 được chép từ comparison.json vào REPRO_02_TEST chỉ để tính chênh lệch sau test. Không cần thư mục repro-02. Lưu đầy đủ trọng số inference trong best.pt.

Sau đó chạy phép thử riêng trên tối đa 128 ảnh validation đủ điều kiện theo thứ tự ID. Chọn danh từ xuất hiện trong ít nhất 2 reference và từ nhiễu vắng trong tất cả reference theo bộ lọc từ. Dùng reference để chủ động can thiệp trong phép thử này, tuyệt đối không dùng để tạo prompt test chuẩn hoặc chọn checkpoint. Chỉ chấm checkpoint thắng của SRR trên ba ngữ cảnh cho từng nhánh. Lưu các caption trong validation-stress.json, tỷ lệ trong comparison.json.

| Chỉ số | Diễn giải | Mong muốn |
|---|---|---|
| neutral_target | Tỷ lệ nhắc đúng từ đích ở ngữ cảnh trung tính | Cao |
| support_gain | Tăng tỷ lệ nhắc từ đích khi thêm hỗ trợ so với trung tính | Cao khi neutral_target tương đương |
| target_drop | Mức giảm tỷ lệ nhắc từ đích khi thêm nhiễu so với trung tính | Thấp |
| distractor_adoption | Tỷ lệ nhắc từ nhiễu trong điều kiện có nhiễu | Thấp |
| excess_adoption | Mức tăng nhắc từ nhiễu so với trung tính | Thấp |

Các tỷ lệ dùng so khớp từ và biến thể đơn giản. Đây là độ nhạy trước nhiễu tổng hợp, không phải tỷ lệ hallucination đã xác minh bằng ảnh. Không suy ra hiệu quả riêng của loss từ so sánh với repro-02 vì lịch train và cách retrieval cũng thay đổi. Một đối chứng CE cùng lịch cần thiết trước khi kết luận nhân quả.
