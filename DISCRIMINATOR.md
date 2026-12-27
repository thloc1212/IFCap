# Flickr30k · Lọc bằng chứng truy hồi

Chạy `bash tools/molab.sh all flickr30k disc-01 --disc` từ commit đã ghim. Launcher chạy nền, mở log và khôi phục tiến độ khi dùng lại cùng lệnh. Ctrl+C đóng trình xem log. Chỉ chạy một session cho mỗi run.

## Dữ liệu và giả định

- Dùng 145.000 caption train và ID nhóm 5 câu từ `annotations/flickr30k/train_captions.json`. Kiểm tra từng hàng khớp với kho vector. Không cần ảnh train.
- Có thêm thông tin các câu cùng ảnh và nhãn yếu từ [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768), một mô hình text đã học trên SNLI và MultiNLI. Cần khai báo hai nguồn giám sát này khi so sánh với IFCap. Tải trọng số đã ghim và kiểm tra SHA-256. Toàn bộ suy luận NLI chạy trên máy chạy thí nghiệm.
- Bản đầu phân loại từng câu. Một câu có thể chứa cả chi tiết đúng và sai. Điểm mâu thuẫn là ước lượng từ văn bản, không phải nhãn xác thực bằng ảnh hay nhãn từng quan hệ.

## Khai thác tự động

1. Tìm câu khác nhóm từ chỉ mục các cặp từ có IDF cao. Xếp theo F1 unigram có trọng số IDF sau stemming. Giữ đối thủ gần nhất có F1 ≥ 0,60 và chi tiết phân biệt ở cả hai phía. Chi tiết đó phải lặp trong ít nhất hai caption của nhóm, IDF ≥ 3 và vắng ở nhóm kia. Không có danh sách màu sắc, vật, động tác hay cặp đối lập định trước.
2. Kiểm tra NLI hai chiều giữa hai câu. Đưa vào nhóm mâu thuẫn nếu cả hai xác suất mâu thuẫn ≥ 0,85. Đưa vào nhóm chưa rõ nếu cả hai xác suất trung lập ≥ 0,65. Bỏ qua các trường hợp còn lại.
3. Lấy một câu thứ ba cùng ảnh với câu dương, cùng chứa chi tiết phân biệt nhưng khác câu sau chuẩn hóa. Dùng câu này làm query. Kiểm tra lại xác suất mâu thuẫn với câu dương < 0,10 và yêu cầu phía đối thủ vẫn đạt ngưỡng của nhóm tương ứng.
4. Lưu chỉ số hàng vào `triples.npz` và metadata vào `triples.json`. Khi resume, kiểm tra checksum và dùng lại các bộ ba. Mô hình NLI chỉ cần trong lần khai thác đầu tiên.

## Training và inference

Một giai đoạn 20 epoch với batch 384, AdamW, warmup 694 bước rồi giảm tuyến tính. GPT-2 pretrained, mapping và bộ lọc mới. LR của GPT-2 và mapping là 2e-5, bộ lọc là 1e-4. Gaussian noise giữ phương sai 0,016.

Mỗi bước tối ưu CE sinh caption cộng 0,10 × CE phân loại có cân bằng ba lớp. Mỗi lớp được giám sát bằng các bộ ba đã khai thác. Nhánh sinh truy hồi online từ query nhiễu, loại cả năm câu cùng ảnh và các bản trùng đã chuẩn hóa. Hard prompt lấy từ truy hồi, có dropout 40% lúc train. Đây cũng là thay đổi so với Repair.

Bộ lọc dùng vector query và vector từng câu. Với năm câu đầu, cộng P(cùng cảnh) − P(mâu thuẫn) vào logit cross-attention. Chỉ bỏ một danh từ khi có câu nhắc đến nó và tất cả câu nhắc đến nó trong top 7 đều có xác suất mâu thuẫn trên 0,80. Trong JSON, `disc_probs` có thứ tự cùng cảnh, mâu thuẫn, chưa rõ. `train_rows` và `attention_bias` phục vụ phân tích.

Validation dùng truy hồi online trên 1.014 ảnh, chọn best bằng CIDEr. Chạy thêm một lượt tắt bộ lọc tại best, giữ nguyên checkpoint và nguồn retrieval. Xem `comparison.json → validation_discriminator`. Đối chứng này đo tác dụng khi suy luận. Để kết luận tác dụng khi train cần một run đối chứng khớp điều kiện. Test dùng retrieval cơ sở tác giả cho 1.000 ảnh và chấm đủ 8 metric một lần tại best. Kết quả ở `KLTNRUNS/ifcap/runs/flickr30k/disc-01/`.
