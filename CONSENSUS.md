# IFCap trên Flickr30k với F-IDF và local attention

Run `consensus-01` kiểm tra xem thông tin trong kho 145.000 caption train có bổ sung được chi tiết cho IFCap khi giữ nguyên vector truy vấn. Mỗi ảnh chỉ có một vector CLIP ViT-B/32. Local attention ở đây hoạt động trên từ trong từng câu. Chưa có tọa độ hoặc đặc trưng vùng ảnh.

## Đánh giá riêng với retrieval phát hành

Để kiểm tra ảnh hưởng của nguồn truy hồi, dùng lệnh sau từ thư mục gốc của bản checkout Molab đã cập nhật. Chọn GPU và tự tải tệp env riêng lên trước.

```bash
bash tools/molab.sh all flickr30k eval-consensus-01 --released-test
```

Chế độ này chỉ đọc trọng số `consensus-01/best.pt` ở epoch 19, kiểm tra SHA-256 và chấm đủ 8 chỉ số trên 1.000 ảnh test. Năm vector cho mapping lấy theo thứ tự câu trong `retrieved_sentences/caption_flickr30k_image_flickr30k_7.json`. Danh từ giữ thứ tự và số đếm từ 3 trở lên trong tệp tương ứng của `retrieved_entity`. Nhánh F-IDF vẫn tự lấy top 64 bằng ViT-B/32 và chọn 8 câu local. Thay đổi soft prompt có thể làm thay đổi trọng số attention trên các câu đó.

Run đã hoàn tất bằng code cũ vẫn giữ nguyên các file cũ. Điểm đầy đủ chấm lại từ caption đã lưu nằm trong [bảng mốc Flickr30k](benchmarks/flickr30k.json), dòng `eval-consensus-01`. Xem [cách đọc bảng so sánh cho run mới](MOLAB.md).

Kết quả riêng trên Drive nằm ở `KLTNRUNS/ifcap/runs/flickr30k/eval-consensus-01/`. Mở `comparison.json` để đọc điểm và chênh lệch CIDEr với các mốc đã đo. Không chọn checkpoint bằng test. Không có bước train. Nếu dán lại sau khi ngắt phiên, lệnh dùng lại dự đoán đã sao lưu nếu có, hoặc chạy lại suy luận khi chưa đủ 1.000 ảnh. Khi đã hoàn tất, lệnh chỉ hiển thị lại kết quả sau bước thiết lập môi trường.

## Chạy huấn luyện ban đầu

Theo [hướng dẫn Molab](MOLAB.md), chọn GPU, tự upload env riêng vào `/marimo/` và dùng bản checkout đã ghim cho run này.

```bash
bash tools/molab.sh all flickr30k consensus-01 --consensus
```

Launcher chạy nền và mở tail. Sau khi hiện PID và tail, Ctrl+C đóng trình xem. Dán lại cùng lệnh ở cùng SHA để xem tiếp hoặc khôi phục epoch đã xác minh. Chỉ xem log trong phiên hiện tại bằng `bash tools/molab.sh tail flickr30k consensus-01`.

## Dữ liệu và tín hiệu đầu vào

- CLIP đóng băng. Dùng vector văn bản train và vector ảnh validation/test đã trích xuất từ bản v1.0. Không cần checkpoint captioner cũ, không cần GT ảnh khi dự đoán.
- [Chỉ mục](src/consensus.py) được dựng một lần trên CPU từ 145.000 câu train và lưu tạm dưới `$IFCAP_HOME/cache` theo SHA-256 của file dữ liệu. Cache tự tạo lại trong phiên mới. Checkpoint lưu chữ ký dữ liệu và trọng số của mô hình. Ổ Drive không lưu lại cache này.
- Tách từ bằng BertPreTokenizer và casefold. IDF của một từ là `1 + ln((N+1)/(df+1))`. Dùng tập từ để tính phiếu và F-IDF, giữ thứ tự và số lần lặp của token cho local attention. Từ vựng tự sinh từ train.
- Đầu đọc tuyến tính cố định dự đoán từ có tần suất từ 10 đến 10% số câu train. Với T là ma trận embedding train chuẩn hóa và Y là ma trận xuất hiện từ, dùng nghiệm ridge `W = (TᵀT + λI)⁻¹ TᵀY` với `λ = trace(TᵀT)/512`. Đầu đọc này dùng thống kê toàn bộ train. Đây là bước tiền xử lý, không có epoch hoặc checkpoint riêng.
- Train dùng embedding câu cộng Gaussian đẳng hướng với phương sai 0,016. Tìm top 64 theo cosine ngay trên GPU từ cùng query nhiễu đó, loại câu đích và mọi bản trùng dãy token. Đây là thay đổi so với cache retrieval train có sẵn của IFCap. Khi suy luận dùng vector ảnh chuẩn hóa, không thêm noise.
- Nhánh gốc nhận query và vector thô của 5 câu đầu. Khi train, hard prompt lấy danh từ đích theo bộ lọc IFCap và che ngẫu nhiên 40%, sắp từ còn lại để giữ thứ tự ổn định. Khi suy luận giữ danh từ xuất hiện trong ít nhất 3 trên 7 câu đầu. Không thêm từ trực tiếp từ đầu đọc tuyến tính vào hard prompt.

## Bước bổ sung trước GPT-2

1. Tính F-IDF giữa từng cặp trong top 64. Điểm bằng hai lần tổng IDF của các từ chung chia cho tổng khối lượng IDF của hai tập từ. Bỏ đường chéo. Chọn câu có trung bình với 63 câu khác cao nhất, rồi lấy thêm 7 câu gần câu đó nhất theo F-IDF trong cùng top 64.
2. Mỗi token có embedding từ, vị trí, vector ngữ cảnh của câu và bảy thông tin bổ sung gồm tỷ lệ phiếu trên 64 câu, điểm tuyến tính, chỉ báo có điểm tuyến tính, IDF chia 10, mức đồng thuận, độ gần câu trung tâm và chỉ báo thuộc câu trung tâm.
3. Bốn đầu attention, chiều 128. Mỗi từ chỉ được nhìn chính nó và tối đa hai từ hai bên trong cùng câu. Che padding. Các token sau bước này tạo bộ nhớ cho cross-attention.
4. Mỗi soft prompt của mapping IFCap kết hợp query gốc để truy vấn bộ nhớ. Cổng sigmoid học riêng theo từng token, khởi tạo gần 0,119. Phần bổ sung được chuẩn hóa theo RMS của soft prompt trước khi cộng. Vector ảnh gốc và thứ tự truy hồi không bị cập nhật bởi bước này.

## Huấn luyện và đọc kết quả

[Runner](src/consensus_run.py) dùng GPT-2 pretrained, mapping và nhánh mới khởi tạo mới. Train đồng thời từ epoch đầu bằng cross-entropy. Seed 30, 20 epoch, batch 256, 566 batch đầy đủ mỗi epoch. AdamW, LR 2e-5 cho GPT-2 và mapping gốc, 1e-4 cho nhánh mới. Warmup 1.041 bước rồi giảm tuyến tính, clip gradient norm 1. BF16 trên GPU hỗ trợ. Smoke dùng tiến trình riêng, kiểm tra gradient và việc loại câu đích.

Drive lưu tại `KLTNRUNS/ifcap/runs/flickr30k/consensus-01/`.

- `train.log` ghi CE, giá trị cổng trung bình và khối lượng attention trên câu đồng thuận. Các chỉ số attention không tự chứng minh chất lượng caption.
- `best.json` lưu lịch sử validation, chọn theo CIDEr cao nhất trên 1.014 ảnh, giữ epoch sớm nhất khi bằng điểm. Chỉ giữ `best.pt` và checkpoint resume đầy đủ gần nhất sau khi xác minh.
- JSON dự đoán mỗi ảnh có câu đồng thuận, 8 chỉ số dòng train (đếm từ 0), trọng số attention tổng hợp theo câu và giá trị cổng. Có thể so với GT sau khi sinh caption.
- `comparison.json` → `validation_local_attention` so sánh điểm fast khi bật nhánh mới, khi tắt trên chính checkpoint tốt nhất và khi lấy trực tiếp câu đồng thuận. `delta_cider` là điểm bật trừ điểm tắt. `delta_vs_retrieval_cider` là điểm bật trừ điểm lấy câu trực tiếp. Tắt nhánh trên checkpoint đã học đo mức phụ thuộc, khác với train lại một baseline cùng cấu hình.
- Sau khi cố định checkpoint, đánh giá mô hình đầy đủ trên 1.000 ảnh test và đối chiếu với câu tác giả, repro-02. Không dùng test để chọn epoch. Lịch train và batch của repro-02 khác cấu hình hiện tại.

## Kiểm thử

Chạy `python -m unittest discover -s tools -p 'test_*.py'` trong môi trường dự án. [Test offline](tools/test_consensus.py) kiểm tra F-IDF, câu trùng, cửa sổ attention, gradient, đường tắt, resume và lựa chọn best. Các test về nhóm tiến trình Linux phải chạy trên Linux.
