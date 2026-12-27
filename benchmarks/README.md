# Flickr30k · So sánh kết quả test

Cập nhật ngày 27/12/2026. Điểm ×100 trên 1.000 ảnh test theo cách chia Karpathy. Mỗi ảnh có 5 câu tham chiếu. B1–B4 là BLEU-1 đến BLEU-4. Dấu — chỉ số liệu chưa có trong nguồn. Các mốc được chọn theo điều kiện thí nghiệm và nguồn có thể kiểm tra. Mỗi tên bài dẫn đến nguồn của hàng đó.

## Mốc của dự án

| Phương pháp | Nhóm | B1 | B2 | B3 | B4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| repro-02 | local | 66.9430 | 48.5025 | 33.8823 | 23.0624 | 22.9092 | 48.5905 | 63.0000 | 16.9851 |
| IFCap-author | local | 67.0153 | 48.4625 | 33.9185 | 23.2685 | 22.9099 | 48.7977 | 64.5238 | 16.9941 |
| repair-02 | local | 67.7750 | 49.7067 | 35.1409 | 24.3977 | 22.7816 | 48.8980 | 64.8947 | 16.6790 |
| eval-consensus-01 | local | 68.1614 | 49.7059 | 34.9212 | 24.0471 | 22.8178 | 49.0757 | 65.1037 | 16.7819 |

- `repro-02` là IFCap huấn luyện lại, epoch 17. Dùng làm đối chứng nếu giữ cùng cấu hình huấn luyện và retrieval.
- `IFCap-author` là caption do tác giả công bố, chấm lại bằng cùng bộ đánh giá của IFCap.
- `repair-02` là mốc trước khi train thêm 10 epoch. Epoch 20 có CIDEr validation cao nhất trong lần chạy đầu, với batch 384.
- `eval-consensus-01` là kết quả của module đã thử, epoch 19. Phần truy hồi cơ sở dùng tệp do tác giả phát hành. Nhánh local dùng B/32.

## Huấn luyện chỉ với caption, encoder chính ViT-B/32

| Phương pháp | Nhóm | B1 | B2 | B3 | B4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [IFCap paper](https://aclanthology.org/2024.emnlp-main.1153.pdf#page=6) | text B/32 | — | — | — | 23.5 | 23.0 | — | 64.4 | 17.0 |
| [DFCap](https://www.researchgate.net/publication/403466205_DFCap_Zero-Shot_Image_Captioning_With_Dynamic_Fusion_Module) | text B/32 | — | — | — | 23.2 | 22.1 | — | 57.3 | 15.5 |
| [Diffusion Bridge](https://arxiv.org/pdf/2608.00994#page=5) | text B/32 | — | — | — | 21.4 | 21.1 | — | 53.0 | 14.5 |
| [MERCap](https://arxiv.org/pdf/2608.00994#page=5) | text B/32 | — | — | — | 23.2 | 22.3 | — | 57.2 | 15.9 |
| [MeaCap InvLM](https://aclanthology.org/2024.emnlp-main.1153.pdf#page=6) | text B/32 | — | — | — | 22.3 | 22.3 | — | 59.4 | 15.6 |
| [ViECap](https://aclanthology.org/2024.emnlp-main.1153.pdf#page=6) | text B/32 | — | — | — | 21.4 | 20.1 | — | 47.9 | 13.6 |
| [DeCap](https://aclanthology.org/2024.emnlp-main.1153.pdf#page=6) | text B/32 | — | — | — | 21.2 | 21.8 | — | 56.7 | 15.2 |

Cùng encoder chính vẫn có thể khác decoder, bộ truy hồi hoặc quy trình suy luận. Điểm công bố được làm tròn. Khi kiểm tra đóng góp của một module, cần có đối chứng bật và tắt module ở cùng điều kiện.

## Mốc có điều kiện khác

| Phương pháp | Nhóm | B1 | B2 | B3 | B4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [TIPCap S4](https://arxiv.org/html/2403.19193v1) | text L/14 | 69.6 | — | — | 26.1 | 23.0 | 49.3 | 65.7 | 17.0 |
| [Adjudicated Captioning](https://arxiv.org/pdf/2607.28986#page=13) | transductive | — | — | — | — | — | — | 72.5 | 18.0 |
| [ReCap + retrieval](https://arxiv.org/pdf/2608.00994#page=5) | synthetic B/32 | — | — | — | 24.1 | 23.1 | — | 65.2 | 17.4 |
| [ROSCap](https://aclanthology.org/2025.findings-emnlp.754.pdf#page=6) | synthetic B/32 | — | — | — | 23.4 | 23.1 | — | 65.6 | 17.6 |
| [PCM-Net + SynC B/32](https://arxiv.org/pdf/2507.18616#page=5) | synthetic B/32 | — | — | — | 28.2 | 23.4 | 50.5 | 65.8 | 17.1 |
| [PCM-Net + SynC L/14](https://arxiv.org/pdf/2507.18616#page=5) | synthetic L/14 | — | — | — | 29.6 | 24.8 | 52.5 | 75.6 | 18.5 |

TIPCap S4 dùng encoder lớn hơn. Adjudicated Captioning huấn luyện lại bộ xếp hạng trên các câu ứng viên của chính benchmark. Nhóm synthetic dùng thêm ảnh sinh. Báo cáo tự động tách riêng các hàng này và để trống chênh lệch.

## Ảnh hưởng của nguồn truy hồi

Trong từng hàng, giữ nguyên trọng số và thay nguồn cho soft prompt lẫn hard prompt cơ sở. Với consensus, nhánh local giữ nguyên nguồn ViT-B/32. Số liệu dưới đây là CIDEr.

| Checkpoint | Tự truy hồi B/32 | Retrieval tác giả | Chênh lệch |
|---|---:|---:|---:|
| IFCap tác giả, suy luận lại trên CPU | 53.7099 | 64.4278 | +10.7179 |
| consensus-01, epoch 19 | 56.6939 | 65.1037 | +8.4098 |

So sánh giữa hai hàng còn chịu ảnh hưởng của lịch học và trọng số. Chỉ dùng bảng này để phân tích nguồn truy hồi. Để phát triển module mới, chọn cấu hình trên validation. Tránh dùng điểm test để chọn siêu tham số.

## File đầu ra

- [flickr30k.json](flickr30k.json) lưu mốc, nguồn và mã kiểm tra của các bộ dự đoán. Đây là dữ liệu đầu vào cho báo cáo tự động.
- Mỗi lần test Flickr30k mới ghi `metrics.json`, `benchmark.csv` và `benchmark.json` vào thư mục kết quả. Delta = điểm run hiện tại trừ điểm tham chiếu đã lưu. Số dương là cao hơn.
- [Cách chạy và nơi lưu kết quả](../MOLAB.md).
