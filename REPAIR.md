# Khôi phục vector đầu vào trước IFCap trên Flickr30k

Thí nghiệm `repair-02` huấn luyện một lần từ GPT-2 Base pretrained, mapping mới và module khôi phục mới. Mô hình không tải trọng số của `repro-02` hay `consensus-01`. Toàn bộ phần học thêm chỉ dùng caption train. Các đặc trưng CLIP ViT-B/32 đã được trích sẵn. Module dùng thông tin cục bộ trong câu, chưa có đặc trưng từng vùng ảnh.

## Mục tiêu và luồng dữ liệu

1. Từ 145.000 caption, lập chỉ mục từ, IDF, các nhóm câu giống nhau sau chuẩn hóa và vector CLIP text 512 chiều. Việc lập chỉ mục không cần tối ưu tham số.
2. Khi train, thêm Gaussian noise với phương sai 0,016 vào vector câu đã chuẩn hóa. Truy hồi 64 câu gần nhất trên GPU. Loại chính câu đích và các bản trùng sau chuẩn hóa. Ở validation và test, dùng vector ảnh thay cho vector text nhiễu.
3. Xét từ trong 12 câu đầu. Với mỗi từ, loại từ đó khỏi hai câu rồi tính F1 unigram có trọng số IDF trên ngữ cảnh còn lại. Cộng bằng chứng từ 63 câu khác, tách nhóm có từ và nhóm thiếu từ. Việc một từ vắng mặt chỉ tạo tín hiệu cho mô hình học. Trong nhánh khôi phục lúc train, che 20% loại từ ngẫu nhiên ở tất cả lần xuất hiện trong cùng lân cận. Giữ nguyên prompt cơ sở.
4. Attention cục bộ trong phạm vi hai từ mỗi phía cung cấp ngữ cảnh. Mô hình dự đoán xác suất từ xuất hiện trong câu đích. Tổng hợp biểu diễn từ theo xác suất và IDF để dự đoán hướng nội dung `z` trong không gian CLIP. Không nối trực tiếp query vào đầu khôi phục.
5. Đưa `normalize(q + g * z)` vào mạng mapping IFCap, với `0 < g < 0.5` do mô hình học cho từng mẫu. Giữ nguyên 5 vector truy hồi cơ sở và hard prompt. GPT-2 sinh câu bằng greedy decoding. Không có chấm lại hay xếp hạng các câu đầu ra.

## Huấn luyện và đánh giá

Hàm mất mát là `CE + 0.10 × recover + 0.05 × verify`. CE dự đoán token tiếp theo của caption. Recover bằng một trừ cosine giữa hướng khôi phục và hướng của caption sạch sau khi trừ vector trung bình tập train. Verify là binary cross-entropy theo IDF cho các từ còn thấy trong nhánh khôi phục. Nhãn từ được tạo từ caption train sau forward. Các hệ số là lựa chọn thực nghiệm ban đầu.

| Cấu hình | Giá trị |
|---|---|
| Số epoch, batch, seed | 20, 384, 30 |
| Bước train | 377 batch đầy đủ mỗi epoch, 7.540 bước tổng cộng |
| Optimizer | AdamW, LR GPT-2 và mapping 2e-5, LR module 1e-4 |
| Lịch học | Warmup 694 bước rồi giảm tuyến tính |
| Precision | BF16 trên GPU hỗ trợ |
| Validation | 1.014 ảnh, B/32 online, 6 metric nhanh mỗi epoch |
| Chọn best | CIDEr validation cao nhất, ưu tiên epoch sớm hơn khi hòa |
| Test | 1.000 ảnh, 8 metric, chỉ checkpoint tốt nhất |

Test dùng retrieval IFCap phát hành cho hai prompt cơ sở như `eval-consensus-01`. Nhánh khôi phục luôn truy hồi online trong kho caption train. Validation không dùng file truy hồi test. Tất cả mô hình dùng chung một lịch train cho các thành phần của run này.

Sau khi chốt best, launcher chấm thêm một lượt validation với nhánh khôi phục bị tắt và cùng trọng số. Xem `comparison.json → validation_repair → delta_cider` để biết chênh lệch bật trừ tắt. Phép đo này kiểm tra tác động tại suy luận. Muốn đo riêng tác động huấn luyện cần train thêm đối chứng khớp cấu hình. Chênh lệch với `eval-consensus-01` so sánh hai hệ thống hoàn chỉnh.

## Chạy và theo dõi

Run mới dùng batch train 384. Validation và test vẫn dùng batch 64. Nếu cần tiếp tục `repair-01` với batch 256, giữ commit `6538ff206af811867bc8d5afe0c8171695ac6a2d` cùng ID cũ. Tránh chạy hai job cùng lúc trên một GPU.

Từ checkout đã ghim đúng commit, sau khi tải env lên Molab, chạy `bash tools/molab.sh all flickr30k repair-02 --repair`. Xem [hướng dẫn launcher](MOLAB.md). Job chạy nền và terminal tự tail. Ctrl+C chỉ tắt trình xem. Dùng lại lệnh cùng SHA và run ID để nối log hoặc resume. Chỉ xem log trong session hiện tại bằng `bash tools/molab.sh tail flickr30k repair-02`.

- Trong log, `recover` và `verify` là hai loss phụ. `gate` là hệ số cập nhật trung bình. `mean_query_cosine` theo dõi mức thay đổi hướng query trên validation.
- Drive lưu kết quả tại `KLTNRUNS/ifcap/runs/flickr30k/repair-02/`, gồm `best.json`, `best.pt`, trạng thái resume gần nhất, `comparison.json` và kết quả test trong `eval/epoch-NNN/flickr30k/`.
- Xem [bảng đối chiếu](benchmarks/README.md) và các tệp `metrics.json`, `benchmark.csv`, `benchmark.json` trong thư mục test.

## Train tiếp từ epoch 20 đến 30

Với GPU và tệp `/marimo/KLTN_DRIVE_PRIVATE.env` đã sẵn sàng, chạy lệnh sau trong thư mục mã nguồn có hỗ trợ `--extend-repair`.

```bash
bash tools/molab.sh all flickr30k repair-02-ext10 --extend-repair
```

Launcher đọc `epoch-020.pt` và lịch sử validation từ `repair-02`, kiểm tra SHA-256 rồi khôi phục trọng số, trạng thái AdamW và bộ sinh số ngẫu nhiên. Mọi kết quả mới được ghi vào `KLTNRUNS/ifcap/runs/flickr30k/repair-02-ext10/`. Giữ nguyên kiến trúc, loss, retrieval và batch 384.

Lịch học cũ đã giảm về 0. Epoch 21 bắt đầu với LR 5e-6 cho GPT-2 và mapping, 2.5e-5 cho nhánh repair. LR giảm theo cosine trong 3.770 bước, không warmup. Khi chạy lại cùng lệnh và commit, launcher nối log nếu job còn chạy hoặc tiếp tục từ epoch đã lưu gần nhất với đúng tiến độ cosine.

Mốc ban đầu là CIDEr validation 56,6500 ở epoch 20. Nếu không epoch nào trong 21–30 vượt mốc này thì epoch 20 vẫn là best. Sau epoch 30, launcher chấm 8 metric test của best. Trong `comparison.json`, xem `validation_gain_vs_repair_02` và `test → <best_epoch> → delta_vs_repair_02` để so sánh với lần chạy đầu.
