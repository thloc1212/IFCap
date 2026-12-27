# Chạy IFCap trên Molab

[Bộ đọc quan hệ](RELATIONS.md) dùng `bash tools/molab.sh all flickr30k relations-01 --relations`. Giữ bộ lọc token, thêm đối chứng bật/tắt nhánh quan hệ trên cùng checkpoint và lưu chênh lệch với token-01.

[Phân biệt từng token retrieval](TOKEN.md) trên Flickr30k dùng `bash tools/molab.sh all flickr30k token-01 --token-disc`. Một giai đoạn, batch 384, 20 epoch. Nhãn được khai thác từ nhóm caption train. Validation có đối chứng bật và tắt bộ lọc tại checkpoint tốt nhất.

[F-IDF và local attention](CONSENSUS.md) trên Flickr30k dùng `bash tools/molab.sh all flickr30k consensus-01 --consensus`. Một giai đoạn, batch 256, 20 epoch. Giữ query gốc và bổ sung bằng chứng từ các cụm từ trong 8 câu được chọn từ top 64.

[Adapter ngữ nghĩa](SEMANTIC.md) cho Flickr30k dùng `bash tools/molab.sh all flickr30k semantic-02 --semantic`. Tự khai thác cặp bằng F_IDF trên 145.000 caption train. Một giai đoạn, batch 256, 20 epoch. Giữ nguyên Gaussian của IFCap, so sánh biểu diễn ảnh trước và sau adapter trên validation.

[Bộ nhớ cặp từ](BINDING.md) trên Flickr30k dùng `RUN_ID=binding-01` và `bash tools/molab.sh all flickr30k binding-01 --binding`. Một stage, 20 epoch, batch 256, CE. Chỉ dùng feature có sẵn và kho caption train.

[Selective Retrieval Reliance](SRR.md) train một giai đoạn từ GPT-2 pretrained và mapping mới. Đặt `RUN_ID=srr-1stage-02` và dùng `bash tools/molab.sh all flickr30k srr-1stage-02 --srr`.

Để fine-tune chung GPT-2, mapping và CPUL, xem [CPUL Joint](JOINT.md) với run `cpul-2stage-01` và cờ `--joint`.

Thí nghiệm [CPUL trên Flickr30k](CPUL.md) dùng checkpoint đã đóng băng của `repro-02` và cờ `--cpul`. Khối lệnh bên dưới dành cho baseline IFCap.

Nhánh `molab` dùng dữ liệu ảnh đã trích xuất từ [IFCap v1.0](https://github.com/boreng0817/IFCap/releases/tag/v1.0), [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) và [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). Các file có SHA-256 trong [tools/assets.json](tools/assets.json). Các bước dưới đây không cần tải ảnh gốc hay chạy lại retrieval.

## Dán một lần để chạy Flickr30k

Chọn máy Linux x86-64 đã có PyTorch và torchvision hỗ trợ CUDA. Upload file riêng `KLTN_DRIVE_PRIVATE.env` vào `/marimo/` mỗi phiên. File cần có biến `RCLONE_CONFIG_B64` chứa remote `kltnbackup`. Launcher chỉ ghi cấu hình của remote này vào `/marimo/secrets/rclone.conf` với quyền 600.

Chạy khối Bash này trong terminal Molab. Lệnh tự cài môi trường, chuẩn bị dữ liệu, kiểm thử một batch, train 20 epoch, chấm validation, chọn best rồi chấm test và lưu kết quả. Sau khi hiện PID, cả setup và training chạy ngầm. Terminal tự mở `tail -n 50 -F` cho log chung. Chờ dòng `Background job started` và thông báo tail trước khi nhấn `Ctrl+C` để đóng trình xem. Khi nhánh có commit mới, dùng SHA đã in ra trong lần đầu để tiếp tục cùng thí nghiệm.

```bash
(
set -euo pipefail
export LC_ALL=C LANG=C
PROJECT=ifcap REPO=https://github.com/thloc1212/IFCap.git BRANCH=molab
DS=flickr30k RUN_ID=repro-03
test -s /marimo/KLTN_DRIVE_PRIVATE.env || { echo "Thiếu KLTN_DRIVE_PRIVATE.env"; exit 1; }
SHA=$(git ls-remote --exit-code "$REPO" "refs/heads/$BRANCH" | cut -f1)
echo "$SHA"
SRC="/marimo/$PROJECT/src-$SHA"
if [ ! -d "$SRC/.git" ]; then
  git clone --single-branch --branch "$BRANCH" "$REPO" "$SRC"
fi
cd "$SRC"
if [ "$(git rev-parse HEAD)" != "$SHA" ]; then git checkout --detach "$SHA"; fi
bash tools/molab.sh all "$DS" "$RUN_ID"
)
```

Trong cùng phiên, `Ctrl+C` chỉ đóng tail của lệnh `all`. Job vẫn chạy khi bạn quay về dấu nhắc. Nếu tắt hẳn phiên Molab, tiến trình nền cũng dừng. Dán lại khối trên để nối vào log của job hiện tại. Không chạy cùng mã trên hai máy vì khóa chống chạy trùng chỉ bảo vệ trong một phiên. Khi mở phiên mới, upload lại file env và dán lại lệnh để tiếp tục từ epoch đã xác minh. Nếu đã hoàn tất, launcher bỏ qua train. Muốn train thí nghiệm mới thì đổi `RUN_ID`.

Log đầy đủ nằm ở `/marimo/ifcap/logs/flickr30k/repro-03.log`. Kết quả lưu tại `kltnbackup:KLTNRUNS/ifcap/runs/flickr30k/repro-03/`. Để chạy COCO với 5 epoch và chấm checkpoint cuối, đổi thành `DS=coco RUN_ID=baseline-01`. NoCaps chỉ dùng để đánh giá.

Launcher tạo môi trường `.venv-molab`, dùng lại PyTorch và torchvision của máy, cài Transformers 4.45.2 và Java 11. Bản gốc dùng Transformers 4.19.2. Cả ba dataset dùng chung 4,83 GB file tải về và khoảng 4,47 GB sau giải nén. Cần thêm chỗ cho môi trường và checkpoint. Mỗi checkpoint đầy đủ có thể chiếm khoảng 2,1 GB.

Dữ liệu dùng chung ở `kltnbackup:KLTNRUNS/ifcap/data/images/v1.0/`. Launcher ưu tiên file local khớp SHA-256, rồi đến Drive. File thiếu trên Drive được bổ sung từ nguồn gốc và kiểm tra bằng `rclone check`. Lỗi kết nối, xác thực hoặc sai checksum sẽ dừng lệnh.

## Đồng bộ Drive trong lúc train

Các run mới trên Molab dùng `epoch_sync=background-v1` tự động. Giữ nguyên SHA cho run đã bắt đầu. Cả train và đồng bộ dùng chung log của launcher.

1. Cuối mỗi epoch, train ghi checkpoint đầy đủ vào ổ tạm. Một tiến trình riêng bắt đầu tính checksum và tải lên Drive. Với Flickr30k, GPU đồng thời sinh caption validation.
2. Sau khi kiểm tra đủ ID và caption tham chiếu, tiến trình báo GPU đã rảnh. Train tiếp tục epoch sau trong khi CPU chấm điểm và Drive đồng bộ. COCO bỏ qua validation. Dòng `[Val]` cho biết điểm đã tính tại máy. Dòng `[Drive] epoch-NNN backup complete` xác nhận sao lưu và dọn bản cũ đã xong.
3. Mỗi run chỉ có một tiến trình sao lưu tại một thời điểm. Nếu mạng chậm đến lần lưu tiếp theo, dòng `Waiting for` báo đang chờ giải phóng chỗ. Cuối vòng train, launcher đợi tiến trình cuối thành công trước khi đánh giá test. Lỗi sao lưu được báo ngay trong log và làm dừng lệnh muộn nhất tại lần bàn giao checkpoint kế tiếp.
4. Drive chỉ nhận marker `.ok` sau khi xác minh checkpoint. Nếu mất phiên, resume từ checkpoint đã xác minh mới nhất. Nếu validation chưa lưu xong, launcher chạy lại validation của checkpoint đó. Phần train vượt trước Drive có thể cần chạy lại. Chờ dòng `Completed` trước khi tắt phiên nếu cần đủ kết quả cuối.

## Flickr30k · 20 epoch và chọn best theo CIDEr

Khối trên đã chạy toàn bộ thí nghiệm. Bảng dưới đây dành cho thao tác riêng trong thư mục mã nguồn khi cần.

| Mục tiêu | Lệnh Bash |
| --- | --- |
| Chỉ chuẩn bị môi trường và dữ liệu | `bash tools/molab.sh setup flickr30k` |
| Kiểm tra best và các epoch đã xác minh | `bash tools/molab.sh status flickr30k repro-03` |
| Chỉ xem log, không tạo job | `bash tools/molab.sh tail flickr30k repro-03` |
| Sinh lại caption và chấm đủ 8 chỉ số cho best | `bash tools/molab.sh eval flickr30k repro-03` |
| Chấm epoch cuối sau khi train xong | `bash tools/molab.sh eval flickr30k repro-03 --epoch 20` |

Lịch Flickr30k mới dùng batch 256 trong 20 epoch, 566 batch mỗi epoch và 11.320 bước. Warmup giảm từ 5.000 xuống 1.041 bước để giữ tỷ lệ 9,2% của lịch gốc. Đây là cấu hình thử nghiệm tăng tốc. Dùng ID mới vì checkpoint cũ có lịch train khác. Sau từng epoch, launcher chấm 1.014 ảnh validation và chọn CIDEr cao nhất. Nếu điểm bằng nhau, giữ epoch sớm hơn. Không dừng sớm. Resume tiếp tục từ checkpoint đầy đủ mới nhất đã xác minh, kể cả khi epoch tốt nhất trước đó có điểm cao hơn.

Tác giả cung cấp retrieval cho test. Riêng validation, launcher dùng ViT-B/32 có sẵn để tìm 7 caption gần nhất trong 145.000 caption train cho từng ảnh, đếm mỗi danh từ tối đa một lần mỗi caption và dùng ngưỡng 3. Đây là cách chọn checkpoint bổ sung của nhánh này. Test vẫn dùng file retrieval và entity gốc, greedy search và 1.000 ảnh test.

Sau khi chốt best, launcher chấm test cho best. Với IFCap gốc, launcher chấm thêm epoch cuối nếu khác best. Các điểm test không thay đổi lựa chọn best. Tại `kltnbackup:KLTNRUNS/ifcap/runs/flickr30k/repro-03/` có các file sau.

- `best.pt` chứa trọng số tốt nhất để inference và đánh giá. `best.json` ghi epoch, CIDEr validation, lịch sử điểm và SHA-256 của `best.pt` cho run mới.
- `validation/epoch-NNN/` chứa caption và điểm validation. `eval/epoch-NNN/flickr30k/` chứa kết quả test.
- `comparison.json` ghi kết quả test theo epoch, chênh lệch với paper IFCap, caption tác giả, `repro-02` và `eval-consensus-01`. Mốc nào không công bố một chỉ số thì không tính chênh lệch cho chỉ số đó.
- Trong thư mục test, `metrics.json` có đủ 8 chỉ số. `metrics-fast.json` giữ 6 chỉ số cho các script cũ. `benchmark.csv` và `benchmark.json` lưu cả điểm tham chiếu lẫn chênh lệch của run hiện tại. Có thể mở CSV bằng Excel.
- Run mới dùng `retention=best-and-latest-v1`. Chỉ giữ một checkpoint đầy đủ `epoch-NNN.pt` để resume, cùng `best.pt` để đánh giá. Script xóa vĩnh viễn các checkpoint đầy đủ cũ trong chính run đó sau khi xác minh bản mới, hoàn tất validation và đối chiếu checksum trên Drive. Vẫn giữ file JSON và checksum nhỏ của từng epoch. Các epoch đã dọn không còn dùng để resume. Với SRR, hai file trọng số chiếm khoảng 2,74 GB, cần thêm khoảng 2,06 GB tạm thời khi sao lưu.

## Các lệnh khác trong thư mục src của SHA đã chọn

Chạy từng lệnh theo nhu cầu. Các lệnh dưới đây giả định terminal đã ở `/marimo/ifcap/src-<SHA>`.

| Mục tiêu | Lệnh Bash |
| --- | --- |
| Chấm caption có sẵn của tác giả | `bash tools/molab.sh score coco` |
| Sinh thử một caption bằng checkpoint gốc | `bash tools/molab.sh eval coco --debug` |
| Sinh lại toàn bộ caption và chấm bằng checkpoint gốc | `bash tools/molab.sh eval coco --full` |
| Chạy nền hoặc tiếp tục và tự mở tail | `bash tools/molab.sh all coco baseline-01` |
| Kiểm tra các epoch đã đồng bộ | `bash tools/molab.sh status coco baseline-01` |
| Chỉ xem log của lệnh all | `bash tools/molab.sh tail coco baseline-01` |
| Chấm checkpoint sau 5 epoch của mình | `bash tools/molab.sh eval coco baseline-01 --epoch 5 --full` |
| Chấm model COCO của mình trên NoCaps | `bash tools/molab.sh eval nocaps baseline-01 --full` |

NoCaps chỉ dùng để đánh giá. Với run ID và không có `--epoch`, lệnh eval chọn best cho Flickr30k và checkpoint mới nhất cho COCO hoặc NoCaps. Các số epoch của launcher bắt đầu từ 1. Checkpoint do tác giả phát hành giữ nguyên tên gốc.

| Dataset | Cấu hình train | Checkpoint gốc để eval | CIDEr × 100 khi chấm lại caption tác giả |
| --- | --- | --- | ---: |
| COCO test, 5.000 ảnh | 5 epoch | coco-indomain-004.pt | 107,9762 |
| Flickr30k test, 1.000 ảnh | 20 epoch | flickr-indomain-0014.pt | 64,5238 |
| NoCaps val overall, 4.500 ảnh | Dùng model COCO | coco-indomain-005.pt | 74,0292 |

`score` chấm caption tác giả. `eval` sinh caption mới. Test cuối run và hai lệnh này đều chấm BLEU-1 đến BLEU-4, METEOR 1.5, ROUGE-L, CIDEr và SPICE 1.0, thang ×100. Cờ `--full` vẫn dùng được. Riêng validation và các phép kiểm tra trên validation giữ 6 chỉ số nhanh. Java chấm METEOR và SPICE trên CPU nên GPU có thể rảnh sau bước sinh caption. Thiếu điểm hoặc lỗi chấm sẽ dừng trước khi đánh dấu hoàn tất. Run đã hoàn tất vẫn giữ nguyên.

Khi dùng checkpoint gốc, kết quả nằm ở `/marimo/ifcap/baseline/`, còn điểm chấm lại nằm ở `/marimo/ifcap/scores/`. Bảng so sánh tự động chỉ áp dụng cho Flickr30k test 1.000 ảnh. Xem [các mốc và nguồn](benchmarks/flickr30k.json). Cột Delta bằng điểm hiện tại trừ điểm tham chiếu. Số âm nghĩa là thấp hơn. Điểm paper thường chỉ có một chữ số thập phân. Các mốc dùng ViT-L/14, ảnh tổng hợp hoặc học lại trên chính benchmark được ghi riêng, để trống cột Delta. Các bài cùng ViT-B/32 vẫn có thể dùng bộ truy hồi và decoder khác.

Khi đánh giá đóng góp của module, giữ nguyên checkpoint khởi tạo, lịch học, seed, nguồn truy hồi, kiểu giải mã và quy tắc chọn best cho hai nhánh bật và tắt module. `repro-02` là đối chứng huấn luyện lại. `eval-consensus-01` dùng trọng số epoch 19 của `consensus-01` với retrieval gốc cho hai prompt cơ sở. Đổi nguồn retrieval cũng có thể làm điểm thay đổi. Dùng validation để thiết kế và chọn mô hình, rồi mới chấm test cho cấu hình đã chốt.

## Khôi phục thí nghiệm

Batch của COCO là 80 và Flickr30k là 256. Giữ LR 2e-5, seed 30, AMP và k bằng 5. Launcher thử một batch trong tiến trình riêng trước khi train. Mỗi epoch ghi model, optimizer, scheduler, AMP, trạng thái ngẫu nhiên và loss. Chỉ checkpoint có marker sau khi sao lưu và kiểm tra mới được chọn để resume. Nếu bị ngắt giữa epoch, phần dở của epoch đó sẽ chạy lại. Run hoàn tất được bỏ qua. Dùng ID khác khi đổi code hoặc cấu hình và tránh chạy cùng ID trên hai máy.

- Drive lưu checkpoint đầy đủ mới nhất, SHA, tham số, phiên bản thư viện, log và kết quả eval tại `kltnbackup:KLTNRUNS/ifcap/runs/<dataset>/<run_id>/`. COCO chỉ dùng checkpoint cuối vì launcher không chọn best trên validation cho COCO.
- Ổ tạm Molab giữ checkpoint gần nhất trong quá trình train. Log chung COCO của lệnh all nằm tại `/marimo/ifcap/logs/coco/baseline-01.log`.
- Có thể kiểm tra cơ chế resume trên CPU bằng `python tools/test_resume.py` trong môi trường đã có torch và numpy.

Các script gốc trong [scripts](scripts/) vẫn dùng cấu trúc thư mục của upstream. Launcher dùng thư mục dữ liệu riêng ngoài Git.
