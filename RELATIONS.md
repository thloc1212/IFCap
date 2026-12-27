# Flickr30k · Quan hệ giữa các từ trong câu retrieval

Chạy từ checkout được ghim với `bash tools/molab.sh all flickr30k relations-01 --relations`. Một giai đoạn 20 epoch, batch 384, 694 bước warmup, phương sai nhiễu 0,016. Khởi tạo GPT-2 pretrained và các nhánh mới. Không nạp checkpoint từ token-01. Launcher giữ best theo CIDEr validation, backup nền, resume và chấm đủ metric test một lần. Xem [hướng dẫn Molab](MOLAB.md).

## Giả thuyết và giới hạn

Trên caption đã lưu của token-01, 607 trong 1.014 ảnh validation có ít nhất một quan hệ được hai caption tham chiếu xác nhận và xuất hiện trong top 7. Trong 1.032 quan hệ như vậy, caption giữ 437. Trong 595 quan hệ thiếu, 548 mất cả một hoặc hai từ. Do đó, mục tiêu là giữ từ và cách gắn từ với nhau. Chỉ đổi thứ tự từ sẽ bỏ sót phần lớn lỗi quan sát được.

Phép kiểm nghiêm ngặt yêu cầu top 7 gộp lại chứa toàn bộ từ nội dung và toàn bộ quan hệ trích xuất của ít nhất một trong năm GT có từ hai quan hệ trở lên. Có 50 ảnh đạt điều kiện. Các bằng chứng có thể nằm rải rác ở nhiều câu và mâu thuẫn với nhau. Phép kiểm phụ thuộc cú pháp, không bao quát từ đồng nghĩa, đồng tham chiếu hay mọi chi tiết thấy trên ảnh. Các cờ nghi ngờ cần được đọc lại cùng GT.

## Mô hình

1. Giữ [bộ lọc token](TOKEN.md) và quy tắc loại caption trùng, cùng nhóm khi train. Tự tạo chỉ mục từ 145.000 caption train qua [spaCy en_core_web_sm](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0) đóng băng. Các quy tắc cú pháp trong `relation_facts.py` giữ vai trò chủ thể, đối tượng, thuộc tính, số lượng, danh từ ghép và giới từ. Không đặt danh sách cặp từ đúng sai. Ghi rõ nguồn giám sát ngoài gồm parser, NLI và ID nhóm khi báo cáo.
2. Với X là ma trận CLIP text chuẩn hóa rồi trừ trung bình train, Y là chỉ báo từ hoặc quan hệ theo caption, dùng hướng chuẩn hóa của từng hàng trong Yᵀ X (Xᵀ X + λI)⁻¹. Chọn λ bằng trace(Xᵀ X) chia số chiều. Toàn bộ phép tính dùng train. Không ước lượng tâm từ ảnh validation/test. Chỉ mục nhỏ lưu trên Drive, các vector được tính lại từ feature có sẵn khi nạp.
3. Mỗi vị trí quan hệ gồm hai từ theo vai trò, loại quan hệ, vector của cả câu nguồn và điểm khớp với truy vấn. Điểm ban đầu tỉ lệ với tổng ba cosine giữa truy vấn và hướng hai từ cùng hướng quan hệ. MLP học phần điều chỉnh có xét cả câu, vai trò và số lần lặp. Attention có vị trí trống và giảm trọng số trùng. Mười vị trí soft prompt đọc bộ nhớ quan hệ qua nhánh residual với hệ số học được. Hard prompt giữ quy tắc của token-01.
4. Loss bằng CE caption + 0,1 loss token + 0,05 loss quan hệ. Một quan hệ có mặt trong ít nhất hai caption cùng ảnh là ưu tiên. Quan hệ chỉ xuất hiện một lần không tham gia loss phụ. So với ứng viên vắng ở cả năm GT, học phân bổ trọng số và ưu tiên theo cặp khi cùng loại, chung một đầu. Vắng trong GT chỉ tạo tín hiệu ưu tiên tương đối. Mô hình không được biết đáp án thực sự của từng ảnh. Nhãn nhóm chỉ truy cập trong hàm loss.
5. Khi inference, truy vấn là vector CLIP ảnh. Dùng top 7 online trên validation và nguồn retrieval tác giả trên test. Không dùng GT làm đầu vào. Khi tắt quan hệ ở validation, bộ lọc từ, hard prompt và trọng số gốc vẫn giữ nguyên. So sánh này chỉ đo hiệu ứng bật nhánh lúc inference. Các thay đổi do quá trình train cần đối chứng bằng run riêng.

## Chẩn đoán

- Log `active` đếm tỷ lệ truy vấn có cả quan hệ ưu tiên và ứng viên vắng mặt. `rivals` yêu cầu thêm cùng vai trò và chung một đầu. `gain` là hệ số residual.
- `comparison.json` có `validation_relations`, `delta_vs_token_01` và các mốc dự án. `relation-audit.csv` và `relation-audit.json` dùng caption validation của cùng checkpoint khi bật và tắt nhánh. `retained` đếm quan hệ giữ lại. `lost_word` đếm quan hệ mất ít nhất một từ. `suspect` đếm ảnh chứ không đếm số lỗi đã xác minh. Cờ này yêu cầu một liên kết GT có trong retrieval bị mất, một liên kết mới vắng ở GT nhưng có các từ đầu và cuối trong GT lẫn retrieval, với một đầu chung và cùng vai trò hoặc đổi giới từ hay vai trò. Các cụm thay thế có thể cùng đúng.
- Chẩn đoán bổ sung `src/relation_probe.py` chạy từ thư mục dữ liệu với `--predictions` là JSON validation đã lưu, `--index` là thư mục có relations.npz và metadata, `--clip` là ViT-B-32.pt và `--out` là CSV. Mỗi dòng so một quan hệ có ít nhất hai GT với một lựa chọn khác cùng loại, chung một đầu, vắng ở GT. Yêu cầu hai câu nguồn khác nhau và cụm tự nhiên không dài quá sáu token. Điểm dương nghĩa là phương án được nhiều GT nhắc đến có điểm cao hơn. Nhiều cặp có thể cùng ảnh. Đây là phép thăm dò trên validation và không phải độ chính xác mô tả ảnh.
