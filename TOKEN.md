# Flickr30k · Phân biệt từng token trong câu retrieval

Trong checkout đã ghim, dùng `bash tools/molab.sh all flickr30k token-01 --token-disc`. Launcher tạo tiến trình nền và theo dõi log. Bấm Ctrl+C sau khi thấy thông báo chạy nền để đóng trình xem. Dán lại cùng lệnh để nối lại log hoặc khôi phục epoch đã xác minh. Mỗi ID chỉ chạy trong một phiên Molab tại một thời điểm.

## Nhãn tự động

Đơn vị là **mỗi lần xuất hiện của một từ** trong bảy caption truy hồi. Tokenizer của kho IFCap tách từ, chuyển về chữ thường và bỏ dấu câu. GPT-2 vẫn dùng BPE riêng cho caption đầu ra. Nhãn phụ thuộc truy vấn. Một từ có thể nhận các nhãn khác nhau khi đổi truy vấn.

- Kho train gồm 145.000 caption, 29.000 nhóm năm câu. Dùng ID nhóm và [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) đóng băng để tạo nhãn yếu. Đây là hai nguồn giám sát bổ sung cần khai báo khi so với IFCap. Không dùng ảnh train hay danh sách cặp đối lập viết tay. Các ngưỡng dưới đây là lựa chọn thiết kế.
- **Support** khi gốc từ xuất hiện trong ít nhất hai caption thuộc nhóm của truy vấn. Các vị trí thiếu bằng chứng được để ngỏ giữa conflict và unknown trong loss online. Token đệm bị loại khỏi loss.
- **Conflict** chỉ được gán sau kiểm tra tại đúng một vị trí. Tái sử dụng file ứng viên văn bản đã kiểm checksum của [disc-01](DISCRIMINATOR.md) nếu có. Nếu thiếu, khai thác lại bằng F-IDF và NLI. Không nạp checkpoint cũ. Căn chỉnh câu cùng nhóm với một câu gần thuộc nhóm khác. Chỉ xét phép đổi một từ lấy một từ, IDF sau stemming ≥ 3 ở hai phía, mỗi từ được nhóm mình xác nhận và vắng ở nhóm kia. Từ thay thế phải có trong truy vấn. Từ nghi sai chỉ xuất hiện một lần trong câu.
- Giữ cặp khi xác suất mâu thuẫn của NLI giảm từ ≥ 0,85 xuống ≤ 0,20 sau đúng một phép sửa. Loại trường hợp có nhiều vị trí cùng đạt. Giữ **nguyên câu retrieval gốc và vị trí** rồi ghép với một truy vấn khác có từ đó, thuộc nhóm của câu retrieval, để dạy cùng vị trí chuyển thành support. Mô hình không nhận câu đã sửa.
- **Unknown** học từ các từ thiếu xác nhận trong những mẫu trung tính và câu cùng nhóm. Trên câu mâu thuẫn, bỏ qua các từ chưa có kết luận. Một từ không được nhắc trong GT vẫn có thể thật sự xuất hiện trong ảnh.

## Huấn luyện và suy luận

1. Train một giai đoạn 20 epoch, batch 384, warmup 694 bước, seed 30. GPT-2 pretrained, mapping và bộ lọc mới cùng cập nhật. Truy vấn train dùng CLIP text B/32 cộng nhiễu phương sai 0,016. Retrieval loại cả năm caption cùng nhóm và các bản trùng sau chuẩn hóa.
2. Tính hướng mỗi từ từ tổng các vector CLIP text đã trừ trung bình, mỗi caption đóng góp một lần cho mỗi từ. Kết hợp độ tương đồng truy vấn, tích hai vector chiếu, IDF và tích chập cửa sổ ±2 từ. Đầu ra có kích thước `[batch, 7, số vị trí, 3]` theo thứ tự support, conflict, unknown.
3. Soft prompt giữ năm vector gốc rồi hiệu chỉnh theo tổng hướng từ có trọng số IDF và `P(support) − P(conflict)`. Giới hạn chuẩn phần hiệu chỉnh ở 0,25 trước khi khôi phục độ dài vector. Hard prompt bỏ phiếu danh từ trên bảy câu. Loại phiếu khi mọi vị trí khớp gốc từ trong câu có xác suất conflict trên 0,60. Giữ danh từ không căn chỉnh được.
4. Loss bằng CE caption cộng 0,1 lần loss token. Mỗi bước lấy thêm 64 cặp đổi truy vấn và 64 mẫu trung tính. Chỉ truy vấn và văn bản retrieval đi vào bộ phân loại. NLI và nhãn nhóm chỉ cần khi tạo nhãn hoặc tính loss.
5. Validation dùng CLIP ảnh với retrieval online, chọn CIDEr cao nhất. So sánh bật và tắt cả hai nhánh lọc trên cùng checkpoint bằng validation. Chấm test đủ metric một lần với retrieval tác giả. Chế độ tắt dùng nguyên đầu vào IFCap trên cùng trọng số đã học. So sánh này đo tác động lúc suy luận, chưa tách được ảnh hưởng của huấn luyện.

## Kiểm tra

- `token_labels.json` và `token_labels.npz` lưu checksum, chỉ mục gốc từ, vị trí nhãn, xác suất trước và sau. Dùng lại khi resume.
- `best.json` lưu `history[].token_discriminator`. Với mỗi nhãn dự đoán theo argmax, `reference_mentions` đếm số lượt từ có IDF theo dạng viết ≥ 3 được ít nhất một caption validation nhắc tới sau stemming. GT chỉ được đọc để thống kê sau sinh. Đây là độ trùng từ, không xác minh đúng sai bằng mắt.
- `flickr30k_generated_captions.json` lưu `token_probabilities` theo thứ tự [từ, support, conflict, unknown] cho 16 ảnh validation đầu tiên và mọi ảnh test. `comparison.json` lưu đối chứng bật/tắt và chênh lệch với các mốc gốc.
- Tùy chọn chạy `src/token_audit.py` từ thư mục dữ liệu như các script huấn luyện, truyền `--run_dir` chứa nhãn và `--out_dir` riêng. Script xuất CSV và JSON từ train. Với 2.000 nhóm, dùng caption đầu cộng nhiễu làm truy vấn, bốn caption đầu cho nhãn và câu thứ năm để đo tần suất nhắc lại. Loại các bản trùng cả năm caption khỏi retrieval. IDF dùng thống kê toàn kho train. Phép thử xếp hạng so sánh cùng một token dưới hai truy vấn, trừ đóng góp của cả hai nhóm khỏi tổng vector của từ. Bỏ trường hợp không còn hướng từ. Các số này chỉ đo tín hiệu text trên cặp đã tuyển chọn, không ước lượng độ chính xác trên ảnh hay CIDEr.
