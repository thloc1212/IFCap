# IFCap trên Flickr30k với adapter ngữ nghĩa

Run `semantic-02` học adapter từ chênh lệch giữa các câu train có ngữ cảnh tương tự. Dùng [F_IDF](src/fidf.py) để tìm và gộp bằng chứng trong ngữ cảnh thật. Mọi cặp đều do thuật toán khai thác. [Phiên bản semantic-01](https://github.com/thloc1212/IFCap/tree/53c27e00fd3fae8845a085bbe66ccb4c05179622) vẫn dùng được với SHA cũ.

## Chạy trên Molab

Theo [hướng dẫn Molab](MOLAB.md), upload file env riêng vào `/marimo/`. Trong bản checkout đã ghim đúng SHA của thí nghiệm, dùng lệnh sau.

```bash
bash tools/molab.sh all flickr30k semantic-02 --semantic
```

Lệnh tự chạy nền, chuẩn bị môi trường, lấy dữ liệu, tạo bộ hướng một lần trên CPU, kiểm tra một batch rồi train. Khi đã hiện PID và tail, Ctrl+C chỉ đóng trình xem. Dùng lại lệnh cùng SHA và ID để nối log hoặc resume từ epoch đã xác minh gần nhất. Chỉ xem log trong phiên hiện tại bằng `bash tools/molab.sh tail flickr30k semantic-02`.

## Khai thác hướng từ caption train

Chỉ đọc `annotations/flickr30k/flickr30k_texts_features_ViT-B32.pickle` cho bước này. File có caption và vector CLIP đã trích xuất. Không dùng ảnh, ID ảnh, đầu ra captioner hoặc reference validation/test để khai thác. Không cần encode thêm cụm từ bằng template.

1. Chuyển chữ thường bằng `casefold`, tách token bằng `BertPreTokenizer`, giữ token chữ hoặc số. IDF tính trên toàn bộ 145.000 câu trước khi gộp những câu có dãy token giống nhau. Mỗi từ được tính một lần trong một câu.
2. Với hai tập unigram A, B, đặt `w(t) = 1 + ln((N + 1)/(df(t) + 1))` và `W(A) = sum(w(t) for t in A)`. Điểm `F_IDF(A,B) = 2 W(A ∩ B) / (W(A) + W(B))`, bằng 0 nếu mẫu số bằng 0.
3. Tìm ứng viên gần đúng bằng chỉ mục đảo. Mỗi câu dùng tối đa 5 từ có IDF cao nhất. Hai câu cần có chung một cặp trong các từ này. Bỏ các khóa trỏ tới hơn 128 câu để giới hạn chi phí. Xếp hạng ứng viên theo F_IDF cả câu, giữ tối đa 8 láng giềng có điểm ≥ 0,48.
4. `SequenceMatcher` căn chỉnh dãy token theo các đoạn trùng nhau. Yêu cầu đúng một đoạn thay thế, có thể có thêm chèn hoặc xóa. Loại nếu từ trong đoạn thay thế cũng xuất hiện ở câu đối diện. Tính lại F_IDF sau khi bỏ hai đoạn thay thế, yêu cầu ≥ 0,65. Bước này vẫn dựa trên token chung nên dễ bỏ sót diễn đạt đồng nghĩa.
5. Gom các lần thay thế giống nhau, cố định thứ tự trái và phải theo thứ tự từ điển. Trong mỗi nhóm, một câu hay một tập từ ngữ cảnh chung chỉ được góp một lần. Bỏ hai vế có cùng dãy gốc từ theo Snowball tiếng Anh. Yêu cầu ít nhất 5 cặp câu có ngữ cảnh khác nhau.
6. Với mỗi cặp câu, chuẩn hóa hai vector CLIP của toàn câu, lấy hiệu trái trừ phải rồi chuẩn hóa hiệu. Lấy trung bình các hiệu này với trọng số F_IDF ngữ cảnh. Giữ các nhóm có cosine trung bình giữa các hiệu khác nhau ≥ 0,20, tính theo tích hai trọng số và loại đường chéo. Chuẩn hóa trung bình để được hướng cuối cùng. Các ngưỡng trên là siêu tham số trong `SETTINGS`.
7. Chỉ gán dấu cho chính những dòng đã góp bằng chứng và các bản trùng sau chuẩn hóa. Vế trái nhận +1, vế phải nhận −1. Không dò cụm từ để mở rộng nhãn sang câu khác. Một câu có thể tham gia nhiều hướng.

Trên bản dữ liệu IFCap v1.0 kiểm tra local có 144.476 dãy token khác nhau, 63.262 kiểu thay thế ứng viên, 643 hướng được giữ, 7.884 cặp câu và 10.786 câu có nhãn phụ (7,44%). Ví dụ `man ↔ woman` có 248 ngữ cảnh và `three ↔ two` có 228. Số lượng có thể thay đổi theo dữ liệu và phiên bản thư viện. Cặp được chọn biểu thị khác biệt trong cách mô tả. Một số cặp như `man ↔ person` có thể cùng đúng với một ảnh. Thuật toán không xác nhận hai câu là đối nghĩa hoặc mô tả hai ảnh khác nhau.

## Mô hình

- Một giai đoạn. Khởi tạo GPT-2 pretrained, mapping và adapter mới. Cập nhật cả ba từ epoch đầu. CLIP ViT-B/32 đóng băng. Không nạp checkpoint captioner cũ.
- Dùng 145.000 caption train, feature và cache retrieval gốc của IFCap. Giữ top 5 cho soft prompt, danh từ đích có mask 40% khi train, ngưỡng 3 trên cache top 7 khi suy luận. Không dùng bộ lọc top 64.
- Lấy hai mẫu độc lập bằng cùng hàm `noise_injection` của IFCap trên một vector text. Cả hai qua cùng adapter. Chỉ mẫu đầu đi qua mapping và GPT-2, nên mỗi batch chỉ chạy GPT-2 một lần. Khi suy luận dùng một vector ảnh chuẩn hóa qua cùng adapter và không thêm noise.
- Adapter 512 → 1024 → 512 dùng LayerNorm, GELU và nhánh residual. Chuẩn hóa vector cập nhật trước khi cộng, hệ số học được bằng 0,2 × sigmoid(gate), khởi tạo 0,1. Chuẩn hóa đầu ra. Các vector caption truy hồi không qua adapter.
- Với mỗi cặp hợp lệ, tính tích vô hướng của hai đầu ra adapter với hướng phân biệt, nhân với nhãn dấu. Loss phụ là trung bình `relu(0.04 - min(score1, score2))`. Cách này ưu tiên sửa mẫu nhiễu yếu hơn. Không có nhãn trong batch thì loss phụ bằng 0. Tổng loss bằng `CE + 0.1 × loss phụ`. Tất cả câu vào batch đều học CE, kể cả khi thiếu nhãn phụ. Giữ nguyên Gaussian đẳng hướng với phương sai 0,016.
- Seed 30, 20 epoch, batch 256, 566 batch đầy đủ mỗi epoch theo cách bỏ batch cuối của IFCap. AdamW, LR 2e-5 cho GPT-2 và mapping, 1e-4 cho adapter, warmup theo lịch Flickr30k của launcher rồi giảm tuyến tính. Clip gradient norm 1. BF16 trên GPU hỗ trợ, FP32 cho adapter và loss phụ.

## Đọc kết quả

Trong Drive tại `KLTNRUNS/ifcap/runs/flickr30k/semantic-02/` có các file sau.

- `fidf.json` lưu tham số, thống kê, từng cặp, độ nhất quán và tối đa ba ví dụ bằng chỉ số dòng train (từ 0). `fidf.npz` chứa hướng, chỉ số dòng, cột, dấu và trọng số ngữ cảnh. Khi resume, launcher lấy lại file và kiểm tra SHA-256. Trước khi dùng nhãn, mô hình kiểm tra cả thứ tự caption train.
- `train.log` ghi CE, loss phụ, tỷ lệ cả hai mẫu cùng đúng dấu và hệ số residual. Một batch smoke tách riêng không lưu trọng số.
- `best.json` lưu lịch sử 20 epoch và chọn best duy nhất theo CIDEr trên 1.014 ảnh validation. Sau khi xác minh giữ `best.pt` và bản resume đầy đủ mới nhất.
- `validation/epoch-NNN/representation.json` so sánh vector ảnh gốc và sau adapter. R@1, R@5 là tỷ lệ ảnh truy hồi được ít nhất một caption đúng trong 5.070 caption validation mã hóa bởi CLIP cố định. Chỉ dùng để chẩn đoán sau khi sinh caption. Bước truy hồi của IFCap vẫn dùng cache train gốc.
- `comparison.json` chấm fast checkpoint tốt nhất một lần trên 1.000 ảnh test, kèm điểm từ caption tác giả và repro-02. Đối chiếu với repro-02 chỉ là tham khảo do khác lịch train và batch. Để quy tác động riêng cho adapter cần baseline cùng lịch và seed.
