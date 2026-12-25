# CPUL trên Flickr30k

Thí nghiệm này kiểm tra một câu hỏi. Với cùng decoder và soft prompt, liệu chọn danh từ theo mức giảm loss dự đoán có cải thiện caption so với ngưỡng tần suất của IFCap?

## Chạy với launcher Molab

Dùng quy trình [setup và chạy nền](MOLAB.md) với `DS=flickr30k`, `RUN_ID=cpul-01` và dòng cuối `bash tools/molab.sh all "$DS" "$RUN_ID" --cpul`. Giữ nguyên SHA, ID và cờ này khi tiếp tục. Launcher kiểm tra GPU, chuẩn bị dữ liệu, thử một batch, tạo nhãn, huấn luyện bộ chọn, chấm điểm và sao lưu. Sau khi thấy PID và tail, Ctrl+C chỉ đóng trình xem. Nếu phiên kết thúc, mở GPU, upload lại env và dán cùng lệnh. Khóa chống chạy trùng chỉ có hiệu lực trong cùng một phiên.

Cần quyền đọc `KLTNRUNS/ifcap/runs/flickr30k/repro-02/best.pt` và `comparison.json` trên Drive. Launcher kiểm tra SHA-256 của trọng số trong [tools/molab.py](tools/molab.py). Thí nghiệm mới ghi vào `runs/flickr30k/cpul-01/`, giữ nguyên run cũ.

## Cách học

- Đóng băng IFCap của `repro-02` epoch 17, bao gồm mapping network và GPT-2. CLIP ViT-B/32 cũng đóng băng. Chỉ MLP hai đầu ra nhận gradient. Random masking 40% thuộc quá trình huấn luyện checkpoint gốc, không dùng ở bước học CPUL.
- Tạo nhãn từ văn bản train. Từ 145.000 caption có 144.485 khóa riêng sau khi bỏ khoảng trắng ở hai đầu. Loại các hàng chứa lại caption mục tiêu sau khi chuẩn hóa chữ hoa và khoảng trắng hoặc thiếu ứng viên. Còn 144.369 mẫu. Dùng 5 caption từ cache `flickr30k_train_seed30_var0.04.json` và feature đã trích xuất. Mỗi query dùng một lần noise injection với phương sai 0,016 như IFCap.
- Mỗi mẫu chọn một danh từ can thiệp. Với xác suất 1/2 lấy ngẫu nhiên trong hai danh từ được nhiều caption hỗ trợ nhất, còn lại lấy ngẫu nhiên trong toàn bộ ứng viên. Giữ nguyên từ 0 đến 2 danh từ khác trong hai prompt. Dùng mẫu rỗng của IFCap khi cần.
- Mỗi nhãn có bốn trường hợp. Chỉ số đầu cho biết có giữ các caption chứa danh từ trong cross-attention, chỉ số sau cho biết có thêm danh từ vào hard prompt. Đặt `U = L10 − L11` và `I = U − (L00 − L01)`. Loss là NLL trung bình trên token caption, có dịch một vị trí khi dự đoán. Bỏ prompt và padding. Cả bốn trường hợp dùng cùng query, retrieval, token đích và model ở chế độ eval. Khi che hết evidence, nhánh attention trả về 0 và vẫn giữ residual query.
- MLP nhận query, embedding CLIP của danh từ, soft prompt trung bình đã chuẩn hóa, tỷ lệ caption hỗ trợ, tỷ lệ hỗ trợ trong top 5, attention mass, cosine query–entity, cosine trung bình của các caption hỗ trợ trong top 5 và cosine trung bình của top 5. Dùng danh từ đã được tách và gộp theo từng caption của IFCap nên không có số lần lặp trong cùng caption.
- MLP 1798 → 256 → 64 → 2 học Smooth L1 trên U và I sau khi nhân 10, trọng số tương ứng 1 và 0,5. I là mục tiêu phụ giúp học biểu diễn chung. Quyết định giữ entity dựa trên U. AdamW, learning rate 0,0003 giảm theo cosine, 20 epoch, batch 256, seed 30. Tạo nhãn theo batch 64, lưu từng phần 16.384 mẫu kèm checksum trong `labels.json`. Mỗi phần đã xác minh được tái sử dụng khi resume.

## Chọn checkpoint và đọc kết quả

Validation và test dùng 7 caption làm nguồn ứng viên, 5 caption đầu cho soft prompt, đúng cấu hình Flickr30k. Cache train chỉ có 5 caption nên ứng viên chỉ xuất hiện ở vị trí 6–7 là một khác biệt cần lưu ý. Validation dùng retrieval ViT-B/32 tạo từ caption train. Test dùng retrieval của tác giả.

Mỗi epoch, hiệu chỉnh một ngưỡng U chung bằng số entity mà IFCap chọn trên toàn bộ validation với support ≥ 3. Xếp các điểm U từ cao xuống thấp, giới hạn tối đa 5 ứng viên mỗi ảnh và lấy ngưỡng giữa hai điểm ở ranh giới ngân sách. Khi hòa điểm, số được chọn có thể thấp hơn. Không dùng caption tham chiếu để đặt ngưỡng. Một ảnh vẫn có thể nhận prompt rỗng. Ngưỡng được lưu cùng điểm validation, áp dụng nguyên trạng cho test.

Chọn epoch có validation CIDEr cao nhất, ưu tiên epoch sớm hơn khi bằng điểm. Chỉ đánh giá checkpoint đã chọn trên test. Giữ fast evaluation với BLEU-1 đến BLEU-4, ROUGE-L và CIDEr. Mỗi ảnh được giải mã greedy một lần. Không tính bốn trường hợp khi sinh caption.

| File trong run | Ý nghĩa |
|---|---|
| `best.pt` | Trọng số MLP, cần ghép với IFCap của repro-02 và ngưỡng trong best.json |
| `best.json` | Epoch được chọn, lịch sử, ngưỡng và tỷ lệ sử dụng hard prompt |
| `epoch-*.pt`, `epoch-*.ok` | Checkpoint có trạng thái optimizer và dấu xác minh để tiếp tục |
| `validation/epoch-*/`, `eval/epoch-*/flickr30k/` | Caption, U và I dự đoán từng entity, số prompt rỗng và metrics |
| `comparison.json` | Chênh lệch so với repro-02 và caption do tác giả phát hành, cùng bộ chấm |

Mốc chính là CIDEr test 63,00 của repro-02. Điểm 64,4 trong [Bảng 1 của IFCap](https://aclanthology.org/2024.emnlp-main.1153.pdf#page=6) là mốc công bố riêng. Việc che cả caption có thể làm mất bằng chứng về nhiều vật thể cùng lúc. I đo tương tác dưới tác động đó. Thí nghiệm này chỉ đánh giá in-domain trên Flickr30k.
