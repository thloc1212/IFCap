# IFCap trên Flickr30k với adapter ngữ nghĩa

Thí nghiệm `semantic-01` kiểm tra liệu adapter có giữ được các chi tiết trong caption khi đầu vào có nhiễu và cải thiện caption sinh từ ảnh. Giữ nguyên Gaussian đẳng hướng của IFCap với phương sai 0,016. Chưa thay đổi phân phối nhiễu theo nội dung, chưa dùng prior hoặc ảnh tổng hợp.

## Chạy trên Molab

Theo [hướng dẫn Molab](MOLAB.md), upload file env riêng vào `/marimo/`. Trong bản checkout đã ghim đúng SHA của thí nghiệm, dùng lệnh sau.

```bash
bash tools/molab.sh all flickr30k semantic-01 --semantic
```

Lệnh tự chạy nền, chuẩn bị môi trường, lấy dữ liệu, kiểm tra một batch rồi train. Khi đã hiện PID và tail, Ctrl+C chỉ đóng trình xem. Dùng lại lệnh cùng SHA và ID để nối log hoặc resume từ epoch đã xác minh gần nhất. Chỉ xem log trong phiên hiện tại bằng `bash tools/molab.sh tail flickr30k semantic-01`.

## Mô hình

- Một giai đoạn. Khởi tạo GPT-2 pretrained, mapping và adapter mới. Cập nhật cả ba từ epoch đầu. CLIP ViT-B/32 đóng băng. Không nạp checkpoint captioner cũ.
- Dùng 145.000 caption train, feature và cache retrieval gốc của IFCap. Giữ top 5 cho soft prompt, danh từ đích có mask 40% khi train, ngưỡng 3 trên cache top 7 khi suy luận. Không dùng bộ lọc top 64.
- Lấy hai mẫu độc lập bằng cùng hàm `noise_injection` của IFCap trên một vector text. Cả hai qua cùng adapter. Chỉ mẫu đầu đi qua mapping và GPT-2, nên mỗi batch chỉ chạy GPT-2 một lần. Khi suy luận dùng một vector ảnh chuẩn hóa qua cùng adapter và không thêm noise.
- Adapter 512 → 1024 → 512 dùng LayerNorm, GELU và nhánh residual. Chuẩn hóa vector cập nhật trước khi cộng, hệ số học được bằng 0,2 × sigmoid(gate), khởi tạo 0,1. Chuẩn hóa đầu ra. Các vector caption truy hồi không qua adapter.
- Dùng [105 cặp cụm từ](src/semantic.py) cố định. Hướng phân biệt là hiệu của hai embedding CLIP đã chuẩn hóa, tiếp tục chuẩn hóa hiệu. Khi một câu chỉ khớp vế trái hoặc phải, nhãn dấu là +1 hoặc −1. Bỏ qua cặp nếu cả hai vế cùng xuất hiện hoặc cùng vắng mặt. Đây là quy tắc khớp từ, có thể bỏ sót từ đồng nghĩa và không xác định vật nào thực sự vắng mặt trong ảnh.
- Với mỗi cặp hợp lệ, tính tích vô hướng của hai đầu ra adapter với hướng phân biệt, nhân với nhãn dấu. Loss phụ là trung bình `relu(0.04 - min(score1, score2))`. Cách này ưu tiên sửa mẫu nhiễu yếu hơn. Không có nhãn trong batch thì loss phụ bằng 0. Tổng loss bằng `CE + 0.1 × loss phụ`. Chưa dùng loss consistency riêng, F-IDF hoặc thay Gaussian.
- Trên bản Flickr30k hiện tại, 80.888 câu có nhãn phụ. Trong đó 52.889 câu có nhãn vật thể, 18.337 màu, 13.579 số lượng, 31.873 hành động và 703 quan hệ. Các nhóm có thể giao nhau. Mọi câu đã vào batch đều dùng cho CE.
- Seed 30, 20 epoch, batch 256, 566 batch đầy đủ mỗi epoch theo cách bỏ batch cuối của IFCap. AdamW, LR 2e-5 cho GPT-2 và mapping, 1e-4 cho adapter, warmup theo lịch Flickr30k của launcher rồi giảm tuyến tính. Clip gradient norm 1. BF16 trên GPU hỗ trợ, FP32 cho adapter và loss phụ.

## Đọc kết quả

Trong Drive tại `KLTNRUNS/ifcap/runs/flickr30k/semantic-01/` có các file sau.

- `train.log` ghi CE, loss phụ, tỷ lệ cả hai mẫu cùng đúng dấu và hệ số residual. Một batch smoke tách riêng không lưu trọng số.
- `best.json` lưu lịch sử 20 epoch và chọn best duy nhất theo CIDEr trên 1.014 ảnh validation. Sau khi xác minh giữ `best.pt` và bản resume đầy đủ mới nhất.
- `validation/epoch-NNN/representation.json` so sánh vector ảnh gốc và sau adapter. R@1, R@5 là tỷ lệ ảnh truy hồi được ít nhất một caption đúng trong 5.070 caption validation mã hóa bởi CLIP cố định. Chỉ dùng để chẩn đoán sau khi sinh caption. Bước truy hồi của IFCap vẫn dùng cache train gốc.
- `contrast_accuracy` chấm tỷ lệ đúng dấu trên các cặp có ít nhất hai reference đồng ý và không có reference trái chiều. `by_type` ghi số cặp và tỷ lệ từng nhóm. Mẫu nhỏ hoặc thiếu nhãn không đủ để kết luận, nhất là nhóm quan hệ.
- `comparison.json` chấm fast checkpoint tốt nhất một lần trên 1.000 ảnh test, kèm điểm từ caption tác giả và repro-02. Đối chiếu với repro-02 chỉ là tham khảo do khác lịch train và batch. Để quy tác động riêng cho adapter cần baseline cùng lịch và seed.
