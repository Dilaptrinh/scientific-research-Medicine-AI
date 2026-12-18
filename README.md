# Medicine AI Research

Backend skeleton cho nghiên cứu nhận diện nhiều loại thuốc trong một ảnh:

```text
Ảnh thuốc -> YOLO detection/crop
           -> few-shot embedding cho ảnh viên -> FAISS retrieval -> VLM trả lời
```

> Đây là dự án nghiên cứu. Kết quả nhận diện không thay thế tư vấn của bác sĩ
> hoặc hướng dẫn sử dụng thuốc chính thức.

## 1. Yêu cầu môi trường

- Windows, Python 3.10 trở lên
- Git và Git LFS
- Có thể dùng PowerShell hoặc terminal tích hợp trong VS Code

## 2. Cài đặt và chạy nhanh (Windows)

```powershell
py -3 --version
git lfs install
git clone https://github.com/Dilaptrinh/scientific-research-Medicine-AI.git
cd scientific-research-Medicine-AI
git lfs pull
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[ml,retrieval,text-rag,routing,speech-to-text]"
Copy-Item .env.example .env
```

Điền `DEEPSEEK_API_KEY` vào `.env`, sau đó tạo Image RAG index một lần và chạy:

```powershell
.\.venv\Scripts\python.exe scripts\build_pill_index.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Mở <http://127.0.0.1:8000/>. Các model runtime đã có trong repo; chỉ cần tự cấp
DeepSeek API key. Không commit file `.env`.

### Nhập câu hỏi bằng giọng nói

Chọn nút micro trong khung chat, nói câu hỏi rồi nhấn micro lần nữa để dừng.
Gipformer nhận dạng lời nói; ViBERT-CAPU khôi phục chữ hoa và dấu câu.
Nội dung sau xử lý sẽ được điền vào ô chat để bạn xem và sửa trước khi gửi.
Nếu có nhiều micro, bấm biểu tượng tìm cạnh danh sách micro, cho phép trình
duyệt truy cập micro, rồi chọn thiết bị muốn dùng.
Lần đầu dùng, ứng dụng cần kết nối mạng để tải các model về máy. Từ những lần
sau, xử lý chạy trên máy đang mở ứng dụng; bản ghi âm không gửi đến dịch vụ bên
ngoài. [Gipformer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
được phát hành theo giấy phép [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/);
[ViBERT-CAPU](https://huggingface.co/dragonSwing/vibert-capu) theo
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). ViBERT-CAPU
tải về khoảng 462 MB khi dùng micro lần đầu.

## 3. Chạy và kiểm tra skeleton

Chạy test:

```powershell
pytest
```

Khởi động API:

```powershell
uvicorn app.main:app --reload
```

Mở tài liệu API tại <http://127.0.0.1:8000/docs>.

Kiểm tra server:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

Kết quả:

```json
{"status": "ok"}
```

Endpoint dự đoán hiện chỉ tích hợp YOLO detection/crop và cần có YOLO weights.

## 3.1. Model runtime

Code adapter YOLO nằm tại
[`app/services/detection.py`](./app/services/detection.py). Các model runtime
được lưu cùng repository (checkpoint lớn dùng Git LFS), nên không cần chép tay:

```powershell
git lfs pull
```

YOLO: `models/yolo/best.pt`; classifier ConvNeXt: `models/final_model.pt`;
Image RAG MobileNet: `models/mobilenet/pill_mobilenet_embedding.pt`.

Adapter nhận ảnh OpenCV dạng `numpy.ndarray`, chạy YOLO, lưu các crop vào
`data/processed/` và trả mỗi detection theo format:

```json
{
  "label": "hop",
  "confidence": 0.92,
  "bounding_box": [100, 80, 350, 500],
  "crop_path": "data/processed/image_001_crop_0.jpg"
}
```

### 3.1.1. Huấn luyện YOLO một lớp và báo cáo thực nghiệm

Trong bài toán này, YOLO chỉ có một lớp `object` để tìm vùng hộp, vỉ hoặc
viên thuốc. YOLO không phân loại ba loại này; bước phân loại crop là một module
khác và không được đưa vào các chỉ số của detector.

Tạo `data/yolo/data.yaml` với `names: [object]`, sau đó chạy:

```powershell
python scripts/train_yolo.py `
  --data data/yolo/data.yaml `
  --model yolov9s.pt `
  --epochs 50 `
  --imgsz 640 `
  --batch 16 `
  --seeds 0
```

Có thể chạy nhiều seed để báo cáo độ ổn định:

```powershell
python scripts/train_yolo.py --data data/yolo/data.yaml --seeds 0,1,2
```

Mỗi run sinh `metrics.json`, `metrics.csv`, `hyperparameters.csv`, trọng số
`best.pt`, cùng các biểu đồ của Ultralytics trong `runs/yolo/`. Bảng metrics
gồm mAP@50, mAP@75, mAP@[50:95], thời gian huấn luyện, thời gian suy luận
trên ảnh, FPS và số tham số. Khi chạy nhiều seed, `summary_statistics.csv`
thêm trung bình và độ lệch chuẩn cho các chỉ số này. `confusion_matrix.png`
là ma trận của detector
giữa `object` và `background`; ô `object → object` là dự đoán đúng, không phải
ma trận phân loại `hop/vi/thuoc`.

## 3.2. YOLO và CNN phân loại loại vật thể

YOLO phát hiện từng vùng thuốc và lưu crop. CNN của Nhựt ở branch
`feature/train-cnn-nhut` là **ConvNeXt-Tiny classifier** với ba nhãn `HOP`,
`VI`, `VIEN`; checkpoint `models/final_model.pt` được dùng để phân loại crop.
MobileNet `pill_mobilenet_embedding.pt` là model khác, tạo embedding cho Image
RAG để tìm ảnh viên thuốc tương tự.

Luồng hiện tại là:

```text
YOLO phát hiện vùng → ConvNeXt phân loại hộp/vỉ/viên
                   → hộp/vỉ: OCR
                   → viên: MobileNet embedding → Image RAG tìm tên thuốc
```

`mobilenet_thuoc_best*.pth` trong các thư mục cũ là model nhận diện tên thuốc,
không phải classifier loại bao bì; không đổi tên file để dùng thay checkpoint
ConvNeXt.

Endpoint trả dạng:

```json
{
  "image_id": "generated-id",
  "detections": [
    {
      "label": "hop",
      "confidence": 0.92,
      "bounding_box": [100, 80, 350, 500],
      "crop_path": "data/processed/generated-id_crop_0.jpg",
      "classification": {
        "label": "hop",
        "confidence": 0.96
      }
    }
  ]
}
```

Checkpoint ConvNeXt lớn, được bỏ qua bởi Git; nếu chưa có trong thư mục `models`,
tải checkpoint đã huấn luyện từ branch `feature/train-cnn-nhut` như hướng dẫn
ở phần workflow bên dưới.

## 4. Cấu trúc thư mục

```text
app/
  api/
    routes.py          # Nhận request và trả response HTTP
  core/                # Cấu hình, logging và hạ tầng dùng chung
  schemas/
    prediction.py      # Format input/output chuẩn
  services/
    detection.py       # Adapter YOLO và lưu crop
    pill_embedding.py   # Encoder few-shot cho ảnh viên thuốc
    retrieval.py       # Adapter FAISS và metadata nguồn
    vlm.py             # Sẽ chứa adapter VLM
  main.py              # Khởi tạo FastAPI

data/
  raw/                 # Ảnh gốc; không commit ảnh thật
  processed/           # Ảnh crop và kết quả tiền xử lý
  annotations/         # Nhãn YOLO và metadata
  pill_dataset/        # Ảnh train embedding, chia theo tên thuốc
  pill_queries/        # Ảnh viên dùng để truy vấn
  pill_index/          # FAISS index và metadata

models/                # Runtime weights (Git LFS cho file lớn)
tests/                 # Unit/API tests
pyproject.toml         # Dependency và cấu hình test
```

`data/` và `models/` chỉ có `.gitkeep` trong Git. Ảnh thật, weights (`.pt`,
`.pth`, `.onnx`) và FAISS index cần được quản lý bằng storage riêng hoặc Git
LFS theo quy định của nhóm.

## 5. Quy ước output giữa các module

YOLO nhận ảnh gốc và trả các detection/crop:

```python
{
    "crop_path": "data/processed/image_001_crop_01.jpg",
    "bounding_box": [100, 80, 300, 400],
    "confidence": 0.95,
}
```

Các script đọc ảnh bằng OpenCV, vì vậy embedding model nhận ảnh màu dạng
`numpy.ndarray` theo thứ tự kênh BGR và trả vector chuẩn hóa. FAISS nhận vector đó và trả
các kết quả gần nhất kèm metadata. VLM
chỉ tổng hợp từ ảnh và các kết quả có nguồn, không tự thay thế dữ liệu model.

## 6. Cách chia việc

### Nhánh data/YOLO

```text
data/raw/
data/annotations/
data/processed/
app/services/detection.py
```

Phụ trách thu thập ảnh, gán bounding box, train YOLO, inference và crop.

### Nhánh few-shot ảnh viên

```text
notebooks/train_pill_embedding_colab.py
app/services/pill_embedding.py
app/services/retrieval.py
scripts/build_pill_index.py
scripts/search_pill.py
scripts/run_pill_search.py
tests/test_retrieval.py
data/pill_dataset/
data/pill_queries/
data/pill_index/
```

Phụ trách fine-tune embedding model cho ảnh viên thuốc, xây FAISS index và ánh
xạ kết quả tới metadata thuốc. Nhánh này không sửa phần CNN phân loại
`HOP/VI/VIEN` trong branch `feature/train-cnn-nhut`.

Có thể test ngay bằng MobileNetV3 pretrained, chưa cần checkpoint đã fine-tune:

1. Hoàn thiện dataset và YOLO.
2. Hoàn thiện CNN phân loại `HOP/VI/VIEN` từ branch `feature/train-cnn-nhut`.
3. Train embedding model cho ảnh viên.
4. Xây FAISS index và metadata.
5. Thêm VLM sau khi retrieval đã trả metadata đáng tin cậy.

```powershell
pip install -e ".[ml,retrieval,dev]"
python scripts/build_pill_index.py
python scripts/search_pill.py data/pill_queries/query.jpg
```

Hoặc chạy một lệnh duy nhất để tự build index nếu cần và nhập ảnh local hoặc
URL trực tiếp:

```powershell
python scripts/run_pill_search.py "https://example.com/pill.jpg"
python scripts/run_pill_search.py "data/pill_queries/query.jpg"
```

Để đánh giá độ chính xác, đặt ảnh chưa dùng để train theo cấu trúc:

```text
data/pill_queries/
├── Vien_DauBaoTu_Glomoti-M_013/
│   ├── test_01.jpg
│   └── test_02.jpg
└── Vien_DauBaoTu_Kremil-S_014/
    └── test_01.jpg
```

Tên thư mục phải trùng với `medicine_id` trong dataset. Chạy:

```powershell
python scripts/evaluate_pill_retrieval.py --queries data/pill_queries
```

Script sẽ in kết quả từng ảnh và tổng hợp Top-1, Top-3. Các ảnh đánh giá phải
được chụp hoặc tách riêng khỏi ảnh dùng để xây FAISS index; nếu dùng lại ảnh
trong `data/pill_dataset/`, kết quả sẽ bị lạc quan giả tạo.

`build_pill_index.py` đọc đệ quy ảnh từ `data/pill_dataset/<medicine_id>/`
(hoặc `data/pill_dataset/VIEN/<medicine_id>/`), tự tạo
metadata tối thiểu từ tên folder và ghi index vào `data/pill_index/`. Nếu bạn đặt
checkpoint local ở `models/mobilenet/pill_mobilenet_embedding.pt`, script sẽ tự
load file đó mà không cần `--checkpoint`. Lần chạy đầu MobileNetV3 pretrained có
thể cần Internet để tải weights. Khi đã fine-tune embedding model, bạn vẫn có
thể truyền checkpoint bằng `--checkpoint` để override.

### RAG ảnh trên crop đã có (`feature/few-shot-rag-img`)

Luồng RAG không phụ thuộc YOLO: nhận một ảnh crop, tạo embedding, tìm các ảnh
gần nhất bằng FAISS, gom các ảnh theo `medicine_id`, áp dụng ngưỡng tin cậy và
tra cứu knowledge base.

Branch này chỉ xử lý ảnh viên thuốc đã được crop sẵn. YOLO vẫn là một pipeline
độc lập và không được gọi bởi CLI hoặc API RAG crop-only.

Index hiện có được xây từ:

```powershell
python scripts/build_pill_index.py `
  --dataset data/pill_dataset/VIEN `
  --output data/pill_index
```

Tạo knowledge base template từ 47 thuốc trong metadata:

```powershell
python scripts/build_medicine_knowledge_template.py
```

Có thể nhập bệnh và nguồn từ file Excel thống kê thuốc:

```powershell
python scripts/import_medicine_knowledge_xlsx.py `
  "D:\Dowloads\CentOS\Thống kê thuốc.xlsx"
```

File `data/medicine_knowledge/medicines.json` hiện có 47 thuốc, 47 bệnh,
47 URL và 9 mô tả nguồn từ Excel. Thông tin web đã được bổ sung cho 36 thuốc:
36 hoạt chất, 32 hàm lượng và 32 cảnh báo. Một số trường vẫn để trống khi
trang nguồn không nêu rõ; không suy đoán các trường này.

Chạy RAG cho một crop đã được YOLO cắt:

```powershell
python scripts/search_pill_rag.py data/processed/crop_001.jpg
```

Mỗi ảnh query được trả về danh sách thuốc Top-k khác nhau. `--top-k` điều khiển
số candidate, còn `--threshold` điều khiển việc trả `match` hay `unknown`:

```powershell
python scripts/search_pill_rag.py `
  "data/pill_queries/Vien_Gout_Coxileb200_034/Coxileb.png" `
  --top-k 3 --threshold 0.75
```

Mặc định similarity dưới `0.75` trả trạng thái `unknown`. Ngưỡng này chỉ là
giá trị ban đầu và cần điều chỉnh bằng tập query độc lập:

```powershell
python scripts/search_pill_rag.py data/processed/crop_001.jpg `
  --threshold 0.80 --top-k 5
```

API crop-only là `POST /api/v1/rag/predict`; endpoint này không chạy YOLO:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/rag/predict `
  -F "image=@data/processed/crop_001.jpg"
```

Response gồm `status`, `answer`, danh sách candidate đã gom theo thuốc,
similarity cao nhất, similarity trung bình, số ảnh mẫu khớp và nguồn.

Để đo accuracy, mỗi ảnh phải nằm trong thư mục mang đúng `medicine_id`; tên
file ảnh không được dùng làm nhãn:

```text
data/pill_queries/
├── Vien_Gout_Coxileb200_034/
│   └── Coxileb.png
└── Vien_DauRang_HapacolCaplet500_026/
    └── Hapacol.png
```

Chạy đánh giá:

```powershell
python scripts/evaluate_pill_retrieval.py `
  --queries data/pill_queries `
  --top-k 3
```

`Top-1` kiểm tra thuốc đúng có đứng đầu hay không; `Top-3` kiểm tra thuốc đúng
có nằm trong ba thuốc khác nhau đầu tiên hay không. Ảnh đặt trực tiếp ngay dưới
`data/pill_queries/` sẽ bị từ chối vì không có nhãn ground truth.

### Các bước còn cần dữ liệu

1. Tách query khỏi ảnh dùng build index và chạy đánh giá Top-1/Top-3.
2. Điền thông tin y khoa và nguồn chính thức cho từng `medicine_id`.
3. Chọn threshold dựa trên validation set, không dùng mặc định 0.75 như
   một kết luận độ tin cậy.

VLM/LLM chưa cần ở giai đoạn này: template answer hiện tại đã trả kết quả
retrieval có nguồn và cảnh báo, tránh để model tự đoán thông tin thuốc.

## 7. Quy trình Git và Pull Request

## 8. Chạy Text RAG và Full RAG local

### Web chat đơn giản

Khởi động server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Mở <http://127.0.0.1:8000/api/v1/chat>, chọn ảnh thuốc và chat nhiều lượt
trong cùng một ô chat.

### Hỏi trực tiếp trong terminal VS Code

Không cần chạy HTTP hoặc mở Swagger:

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Sau đó nhập câu hỏi tại:

```text
Câu hỏi: Becacold-E có thành phần chính là gì?
```

Nhập `thoat` để kết thúc. Index phải được tạo trước bằng
`scripts/build_text_index.py`.

### Chạy API (tùy chọn)

Khởi động API bằng PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Mở <http://127.0.0.1:8000/docs>. Text RAG có thể hỏi trực tiếp bằng
`POST /api/v1/text-rag/query`:

```json
{
  "question": "Becacold-E có thành phần chính là gì?"
}
```

Tạo index Text RAG local một lần (lần đầu model embedding có thể cần tải về):

```powershell
.\.venv\Scripts\python.exe scripts\build_text_index.py
```

Lệnh này đọc `docs/rag-text/thuoc_48.csv` (thông tin thuốc) và
`docs/rag-text/bao_bi_hop.csv` (mô tả hộp quan sát từ ảnh tham chiếu; hỗ trợ
UTF-8 và Windows-1258), tạo embedding TF-IDF hoàn toàn offline và tạo:

```text
data/text_index/text.index
data/text_index/text.json
data/text_index/text_model.json
```

Sau đó API chỉ đọc FAISS local, không gọi Gemini, Hugging Face hay dịch vụ
online nào.

Khi đã có FAISS image index, dùng `POST /api/v1/full-rag/predict` với:

- `image`: ảnh crop viên thuốc;
- `question`: câu hỏi, ví dụ `Thuốc này dùng để điều trị bệnh gì?`.

Endpoint sẽ nhận diện thuốc bằng Image RAG trước, sau đó truyền tên thuốc vào
Text RAG để trả lời. Image index cần được tạo trước bằng
`scripts/build_pill_index.py`; nếu chưa có `data/pill_index/pills.index` và
`pills.json`, endpoint sẽ trả HTTP 503 thay vì giả kết quả.

### Chat pipeline local + LLM diễn đạt

Web chat mặc định dùng `POST /api/v1/medicine-chat`, nhận câu hỏi văn bản và
ảnh tùy chọn. Tin nhắn chữ được Semantic Router phân loại bằng các câu mẫu và
embedding đa ngôn ngữ chạy local; DeepSeek chỉ tạo câu trả lời, không phân loại.
Các luồng gồm chào hỏi, liệt kê thuốc theo công dụng, tra cứu thuốc và trò chuyện
thông thường. Câu không đủ độ tin cậy để vào luồng tra cứu sẽ đi vào trò chuyện
thông thường, không gọi RAG thuốc. Câu hỏi về thuốc dùng Text RAG và Graph RAG;
yêu cầu liệt kê chỉ tìm trong mục "Chỉ định"; chat thông thường chỉ gửi nội dung
hội thoại tới DeepSeek. Encoder được tải và cache khi chạy lần đầu. API key chỉ
được đọc ở backend từ `DEEPSEEK_API_KEY`; không gửi key xuống trình duyệt.

Khi có ảnh, endpoint chạy pipeline đầy đủ:

```text
ảnh → YOLO local → crop từng vật thể → ConvNeXt phân lớp hộp/vỉ/viên
     → hộp/vỉ: OCR tên thuốc
     → viên: top-3 Image RAG cho từng crop
     → Graph RAG xếp hạng tổ hợp bằng độ tương đồng ảnh và quan hệ hỗ trợ
     → Text RAG cho các ứng viên → DeepSeek Flash trả lời theo lịch sử hội thoại
```

Mỗi lượt chat trả `workflow_run` qua API và có nút **Xem chi tiết kết quả** bên
dưới câu trả lời. Tệp được lưu trong
`data/processed/workflow_runs/<conversation_id>/<run_id>/`. Thư mục `input/`
lưu câu hỏi, lịch sử gần nhất và ảnh gốc nếu có. Với ảnh, thư mục còn có ảnh YOLO
đánh dấu vùng phát hiện, từng crop, kết quả phân loại, OCR hoặc danh sách ảnh
thuốc gần giống, cùng các bước tra cứu và câu trả lời. Với câu hỏi chữ, workflow
lưu route được chọn, độ tin cậy và các bước tra cứu đã chạy. Text RAG còn có
mô tả bao bì mẫu trong
`docs/rag-text/bao_bi_hop.csv`; câu hỏi về màu/diện mạo hộp sau khi gửi ảnh trước
được tra cứu trong các ứng viên của cuộc trò chuyện. Nếu thiếu mô tả ảnh tham
chiếu, hệ thống không được xác nhận thuốc chỉ dựa vào màu hộp.
Các ứng viên thuốc từ ảnh gần nhất được giữ làm ngữ cảnh cho câu hỏi tiếp theo;
ứng viên vẫn được xem là chưa xác nhận và không được hiểu là thuốc người dùng
đang uống. Nếu khôi phục một cuộc trò chuyện cũ không còn danh sách ứng viên ở
trình duyệt, backend lấy tên thuốc từ kết quả có cấu trúc của lượt xử lý ảnh gần
nhất, không trích tên từ câu trả lời tự nhiên của AI.
Nhấn **Cuộc trò chuyện mới** sẽ xóa các thư mục workflow cũ; dữ liệu của lượt
hiện tại được giữ tối đa 30 ngày và thư mục hết hạn được dọn định kỳ khi server
đang chạy.

Graph RAG đọc các quan hệ hỗ trợ từ `support.csv` và xung đột từ
`conflict.csv`. Quan hệ hỗ trợ cộng điểm nhẹ khi xếp hạng; xung đột được trả
về dưới dạng cảnh báo, không làm mất ứng viên đã nhận diện bằng ảnh. Không tìm
thấy quan hệ trong CSV không đồng nghĩa với việc phối hợp thuốc an toàn.
Ảnh không được gửi lên DeepSeek; model chỉ nhận câu hỏi và context text từ các
thành phần local. Web chat dùng `deepseek-flash` ở chế độ non-thinking và giới
hạn đầu ra 2.048 tokens để giảm chi phí. Nếu thiếu YOLO/CNN checkpoint,
Image/Text FAISS index, knowledge base, Graph RAG CSV hoặc
`DEEPSEEK_API_KEY`, API trả lỗi thay vì tạo giả. Checkpoint CNN phân lớp cần có
tại `models/final_model.pt` hoặc được cấu hình bằng `TYPE_MODEL_PATH`.

#### Contract và các tình huống của `/api/v1/medicine-chat`

Gửi `multipart/form-data` gồm `question` (bắt buộc), `image` (file ảnh, tùy
chọn), `history` (JSON string tùy chọn, mặc định `[]`) và
`medicine_candidates` (tên ứng viên từ ảnh trước, JSON array tùy chọn, tối đa
10 tên). History chỉ nhận `role` là `user`/`model`, các `parts` phải chứa text;
endpoint chỉ dùng 10 tin nhắn gần nhất. Endpoint nhận file upload, không nhận
URL ảnh trực tiếp.

- **Không có ảnh:** Semantic Router chọn route dựa trên câu mẫu đã khai báo.
  Chào hỏi được trả lời trực tiếp; chat thông thường không gọi RAG; yêu cầu
  liệt kê thuốc chỉ tìm trong mục "Chỉ định"; câu hỏi về thuốc truy vấn Text RAG
  và Graph RAG khi xác định được thuốc. Nếu không đủ tin cậy để chọn route, câu
  được xử lý như chat thông thường, trừ câu hỏi về bao bì/màu sắc có ứng viên
  thuốc từ ảnh trước thì tiếp tục tra cứu Text RAG trong các ứng viên đó.
  `image_status=not_run`.
- **Gửi ảnh:** ảnh được giữ trong tin nhắn đã gửi, còn phần đính kèm trên thanh
  nhập sẽ tự xóa sau khi đưa ảnh vào yêu cầu.
- **Có ảnh và OCR đọc được tên trên hộp/vỉ:** trả loại vật thể, confidence,
  OCR text và đưa OCR text vào các bước Graph/Text RAG như ứng viên.
- **Có ảnh và phân loại là viên:** MobileNet embedding truy vấn Image RAG.
  Chỉ ứng viên vượt threshold mới được dùng để xếp hạng tổ hợp, tra cứu Text RAG
  và tạo câu trả lời. Ứng viên dưới threshold vẫn xem được trong kết quả
  MobileNet của workflow để người dùng kiểm tra, nhưng không được trình bày như
  nhận diện hợp lệ.
- **YOLO không tìm thấy vật thể, OCR không đọc được, hoặc Image RAG không có
  ứng viên:** trả các cảnh báo/kết quả tương ứng; không có tên thuốc được xác
  nhận. DeepSeek nhận giới hạn này để có thể hỏi người dùng ảnh/thông tin rõ hơn.
- **Nhiều vật thể:** xếp hạng tối đa 5.000 tổ hợp, trả top-3. Điểm dùng độ
  tương đồng Image RAG trung bình cộng `0.05` cho mỗi quan hệ hỗ trợ. Xung đột
  chỉ tạo cảnh báo, không trừ điểm hoặc loại ứng viên.

Response gồm `answer`, `medicine_name`, `source`, `image_status`, `predictions`,
`graph_warnings`, `candidate_combinations` và `workflow_run`. `predictions`
chứa nhãn và confidence theo từng vật thể; `top_k` chứa OCR/Image RAG
candidates. `source` hiện là nguồn Text RAG đầu tiên; `image_similarity` không
được endpoint này điền (trả `null`). Với lỗi `503`, `detail` gồm `message` và
`workflow_run` để vẫn mở được các kết quả đã hoàn thành trước khi pipeline dừng.
Không có quan hệ trong CSV không có nghĩa là phối hợp thuốc an toàn;
OCR/Image RAG chỉ là ứng viên, không xác nhận thuốc.

Các lỗi input chính: `422` thiếu/câu hỏi rỗng; `400` history sai JSON hoặc ảnh
rỗng/hỏng; `413` ảnh trên 10 MB; `415` MIME không phải ảnh; `503` thiếu model,
index, dữ liệu, thư viện ML hoặc cấu hình/kết nối DeepSeek.

#### CNN phân lớp của Nhựt

Checkpoint mặc định là **ConvNeXt-Tiny classifier**, không phải MobileNet. Tên
lớp là `HOP`, `VI`, `VIEN`; code pipeline chuẩn hóa thành `hop`, `vi`, `vien`.
Classifier cũng hỗ trợ checkpoint **Swin-T** có `model_id=swin_t`; có thể thử
checkpoint trong thư mục tải về bằng cách đặt `TYPE_MODEL_PATH` tới file đó.
ConvNeXt vẫn mặc định vì kết quả Swin-T chưa được so sánh trên cùng một tập
test với model đang dùng.

Checkpoint ConvNeXt `models/final_model.pt` được cung cấp qua Git LFS.
MobileNet `models/mobilenet/pill_mobilenet_embedding.pt` vẫn dùng riêng cho
Image RAG.

#### Chạy thử từng công đoạn bằng terminal

Cài các phần phụ thuộc của pipeline:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ml,retrieval,text-rag,routing]"
```

Mở menu tương tác:

```powershell
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py
```

Hoặc chạy trực tiếp từng bước bằng đường dẫn ảnh máy tính hoặc URL ảnh công khai:

```powershell
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py status
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py yolo --image "https://example.com/medicine.jpg"
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py classify --image "data\pill_dataset\VIEN\example.jpg"
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py image-rag --image "https://example.com/pill-crop.jpg"
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py graph-rag --question "Thuốc A có xung đột với thuốc B không?"
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py text-rag --question "Công dụng và liều dùng của thuốc A?"
.\.venv\Scripts\python.exe scripts\try_medicine_workflow.py pipeline --image "https://example.com/medicine.jpg" --question "Giúp tôi kiểm tra các thuốc này."
```

`status` báo model và index nào đang có. `classify` chạy ConvNeXt trên một ảnh
crop; `pipeline` chạy YOLO rồi phân loại từng crop. Nếu thiếu checkpoint, CLI sẽ
báo chính xác file cần có.
Ảnh URL phải là HTTP(S), trỏ tới địa chỉ IP công khai và không vượt quá 10 MB.
Đường dẫn `example.com` ở lệnh mẫu cần thay bằng URL ảnh thật.

Endpoint cũ `POST /api/v1/rag-chat` vẫn được giữ lại; endpoint này yêu cầu ảnh
và chạy YOLO → Image RAG → Graph RAG hỗ trợ → Text RAG → Gemini, không chạy
MobileNet phân lớp/OCR.

Pipeline đầy đủ theo loại vật thể dùng `POST /api/v1/medicine-pipeline`:

```text
ảnh → YOLO từng object → crop → CNN hop/vi/vien
     → hop/vi: OCR tên thuốc
     → vien: Image RAG top-3
     → Graph RAG tổ hợp thuốc → Text RAG từng thuốc
```

Pipeline này cần checkpoint ConvNeXt 3 lớp tại `models/final_model.pt` và OCR
`rapidocr-onnxruntime`. MobileNet embedding tiếp tục dùng cho Image RAG sau khi
crop được phân loại là viên. Kết quả luôn ghi là dự đoán, không khẳng định.

Web chat cần DeepSeek API key; các endpoint Gemini cũ vẫn dùng Gemini key riêng.
Cấu hình nằm trong file `.env` ở thư mục gốc (file này đã được Git bỏ qua):

```text
DEEPSEEK_API_KEY=điền_key_mới_của_bạn
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_TIMEOUT=60
DEEPSEEK_MAX_TOKENS=2048
GEMINI_API_KEY=điền_key_mới_của_bạn
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TIMEOUT=120
YOLO_MODEL_PATH=models/yolo/best.pt
TYPE_MODEL_PATH=models/final_model.pt
```

Có thể tạo từ mẫu bằng cách copy `.env.example` thành `.env`. Không commit file
`.env`, không đưa API key vào README/source code, và không gửi key trong chat.

Chạy hỏi ảnh trong terminal VS Code:

```powershell
.\.venv\Scripts\python.exe -m app.main --gemini
```

Endpoint `POST /api/v1/gemini/vision` vẫn tồn tại để kiểm thử Gemini Vision
trực tiếp, nhưng không được web chat sử dụng. Model mặc định là
`gemini-3.8-flash`; có thể đổi bằng
`$env:GEMINI_MODEL`.

Để đàm thoại nhiều lượt, gửi thêm trường `history` dạng JSON. Sau lượt đầu,
client lưu câu hỏi/trả lời rồi gửi lại ở lượt kế tiếp:

```json
[
  {"role": "user", "parts": [{"text": "Thuốc này là thuốc gì?"}]},
  {"role": "model", "parts": [{"text": "Ảnh cho thấy ..."}]}
]
```

Mỗi lượt vẫn gửi lại ảnh cùng câu hỏi mới. Gemini sẽ dùng ảnh và lịch sử để
trả lời tiếp, không lặp cảnh báo dài nếu đã nói ở lượt trước.

Các branch hiện có trên GitHub:

```text
main
feature/few-shot-rag-img
feature/graph-neo4j
feature/rag-text
feature/train-cnn-nhut
feature/yolo
integration/all-features
```

Quy ước hiện tại:

- `main`: code đã review và tài liệu/quy ước dùng chung; không code trực tiếp.
- `feature/yolo`: YOLO detection và crop.
- `feature/train-cnn-nhut`: ConvNeXt-Tiny classifier cho `HOP`, `VI`, `VIEN`.
- `feature/few-shot-rag-img`: embedding ảnh viên, FAISS và metadata nguồn.
- `feature/graph-neo4j`: Graph RAG.
- `feature/rag-text`: Text RAG.
- `integration/all-features`: tích hợp các pipeline.

Tên branch dùng chữ thường, dấu gạch ngang và mô tả đúng một task. Không dùng
chung một branch cho nhiều task không liên quan. Nếu branch cần code từ branch
khác, ghi rõ dependency trong PR và thống nhất schema giữa hai bên.

Tạo branch mới:

```powershell
git switch main
git pull origin main
git switch -c feature/<ten-task>
```

Sau khi hoàn thành một lát cắt có thể chạy/test được:

```powershell
git add .
git commit -m "feat: <mo-ta-ngan>"
git push -u origin feature/<ten-task>
```

Tạo Pull Request từ branch đó vào `main`. PR nên có:

- Mục đích và các file đã thay đổi
- Input/output của module
- Lệnh test đã chạy
- Phần chưa triển khai hoặc giới hạn hiện tại

Trước khi tạo PR, chạy tối thiểu:

```powershell
python -m pytest
git diff --check
git status --short
```

Không commit secrets, ảnh người dùng, weights lớn hoặc dữ liệu thật vào
repository. Không code trực tiếp trên `main`.
