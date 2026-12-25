# Chạy IFCap trên Molab

Nhánh `molab` dùng dữ liệu ảnh đã trích xuất từ [IFCap v1.0](https://github.com/boreng0817/IFCap/releases/tag/v1.0), [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) và [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). Các file có SHA-256 trong [tools/assets.json](tools/assets.json). Các bước dưới đây không cần tải ảnh gốc hay chạy lại retrieval.

## Chuẩn bị một phiên GPU

Chọn máy Linux x86-64 đã có PyTorch và torchvision hỗ trợ CUDA. Upload file riêng `KLTN_DRIVE_PRIVATE.env` vào `/marimo/` mỗi phiên. File cần có biến `RCLONE_CONFIG_B64` chứa remote `kltnbackup`. Launcher chỉ ghi cấu hình của remote này vào `/marimo/secrets/rclone.conf` với quyền 600.

Chạy trong Bash. Lần đầu lấy SHA của nhánh, lưu lại SHA in ra để dùng khi resume. Nếu đã có SHA, thay dòng gán SHA bằng giá trị đã lưu.

```bash
(
set -euo pipefail
export LC_ALL=C LANG=C
PROJECT=ifcap REPO=https://github.com/thloc1212/IFCap.git BRANCH=molab DS=coco
SHA=$(git ls-remote --exit-code "$REPO" "refs/heads/$BRANCH" | cut -f1)
echo "$SHA"
test -s /marimo/KLTN_DRIVE_PRIVATE.env
SRC="/marimo/$PROJECT/src-$SHA"
if [ ! -d "$SRC/.git" ]; then
  git clone --single-branch --branch "$BRANCH" "$REPO" "$SRC"
fi
git -C "$SRC" checkout --detach "$SHA"
cd "$SRC"
bash tools/molab.sh setup "$DS"
)
```

Setup tạo môi trường `.venv-molab`, dùng lại PyTorch và torchvision của máy, cài Transformers 4.45.2 và Java 11. Bản gốc dùng Transformers 4.19.2. Setup chỉ chuẩn bị môi trường và dữ liệu. Cả ba dataset dùng chung 4,83 GB file tải về và khoảng 4,47 GB sau giải nén. Cần thêm chỗ cho môi trường và checkpoint. Mỗi checkpoint đầy đủ có thể chiếm khoảng 2,1 GB.

Dữ liệu dùng chung ở `kltnbackup:KLTNRUNS/ifcap/data/images/v1.0/`. Launcher ưu tiên file local khớp SHA-256, rồi đến Drive. File thiếu trên Drive được bổ sung từ nguồn gốc và kiểm tra bằng `rclone check`. Lỗi kết nối, xác thực hoặc sai checksum sẽ dừng lệnh.

## Chạy trong thư mục src của SHA đã chọn

Chạy từng lệnh theo nhu cầu. Các lệnh dưới đây giả định terminal đã ở `/marimo/ifcap/src-<SHA>`.

| Mục tiêu | Lệnh Bash |
| --- | --- |
| Chấm caption có sẵn của tác giả | `bash tools/molab.sh score coco` |
| Sinh thử một caption bằng checkpoint gốc | `bash tools/molab.sh eval coco --debug` |
| Sinh lại toàn bộ caption và chấm bằng checkpoint gốc | `bash tools/molab.sh eval coco --full` |
| Train mới với một mã riêng | `bash tools/molab.sh run coco baseline-01` |
| Tiếp tục sau khi chạy lại setup cùng SHA | `bash tools/molab.sh resume coco baseline-01` |
| Kiểm tra các epoch đã đồng bộ | `bash tools/molab.sh status coco baseline-01` |
| Xem log trong terminal khác | `bash tools/molab.sh logs coco baseline-01` |
| Chấm checkpoint sau 5 epoch của mình | `bash tools/molab.sh eval coco baseline-01 --epoch 5 --full` |
| Chấm model COCO của mình trên NoCaps | `bash tools/molab.sh eval nocaps baseline-01 --full` |

Thay `coco` bằng `flickr30k` cho thí nghiệm Flickr30k. NoCaps chỉ dùng để đánh giá. Bỏ `--epoch` để lấy epoch đã xác minh gần nhất. Các số epoch của launcher bắt đầu từ 1. Checkpoint do tác giả phát hành giữ nguyên tên gốc.

| Dataset | Cấu hình train | Checkpoint gốc để eval | CIDEr × 100 khi chấm lại caption tác giả |
| --- | --- | --- | ---: |
| COCO test, 5.000 ảnh | 5 epoch | coco-indomain-004.pt | 107,9762 |
| Flickr30k test, 1.000 ảnh | 30 epoch | flickr-indomain-0014.pt | 64,5238 |
| NoCaps val overall, 4.500 ảnh | Dùng model COCO | coco-indomain-005.pt | 74,0292 |

`score` dùng caption và tham chiếu trong file kết quả của tác giả. `eval` sinh caption mới. Mặc định chấm BLEU-1 đến BLEU-4, ROUGE-L và CIDEr theo thang ×100. Thêm `--full` để chạy thêm METEOR và SPICE bằng Java. Khi dùng checkpoint gốc, kết quả nằm ở `/marimo/ifcap/baseline/`, còn điểm chấm lại nằm ở `/marimo/ifcap/scores/`.

## Khôi phục thí nghiệm

Train giữ batch 80, LR 2e-5, seed 30, AMP và k bằng 5. Launcher thử một batch trong tiến trình riêng trước khi train. Mỗi epoch ghi model, optimizer, scheduler, AMP, trạng thái ngẫu nhiên và loss. Chỉ checkpoint có marker sau khi sao lưu và kiểm tra mới được chọn để resume. Nếu bị ngắt giữa epoch, phần dở của epoch đó sẽ chạy lại. Run hoàn tất được bỏ qua. Dùng ID khác khi đổi code hoặc cấu hình và tránh chạy cùng ID trên hai máy.

- Drive lưu các epoch đã kiểm tra, SHA, tham số, phiên bản thư viện, log và kết quả eval của run tại `kltnbackup:KLTNRUNS/ifcap/runs/<dataset>/<run_id>/`.
- Ổ tạm Molab giữ checkpoint gần nhất trong quá trình train. Xem log COCO bằng `tail -n 50 -F /marimo/ifcap/runs/coco/baseline-01/train.log`.
- Có thể kiểm tra cơ chế resume trên CPU bằng `python tools/test_resume.py` trong môi trường đã có torch và numpy.

Các script gốc trong [scripts](scripts/) vẫn dùng cấu trúc thư mục của upstream. Launcher dùng thư mục dữ liệu riêng ngoài Git.
