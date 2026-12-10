# Mini Search Engine (Local Files)

Ứng dụng web nạp nhiều tệp `.txt`, lập chỉ mục ngược bằng HashMap tự viết và xếp hạng kết quả bằng TF-IDF, tìm kiếm theo từng phím gõ.

## 1. Yêu cầu của đề

- **Thuật toán:** tự xây Inverted Index bằng HashMap (có chuẩn hóa văn bản và loại stop-word), xếp hạng bằng TF-IDF.
- **Sản phẩm:** giao diện sạch cho phép upload nhiều tệp `.txt`, tìm truy vấn nhiều từ, xem kết quả xếp hạng có preview và highlight từ khóa, hiển thị thời gian tìm.

Trang chính `/` chỉ làm đúng các việc trên. Các phần bonus nằm ở trang riêng `/advanced.html` (xem mục 6).

## 2. Cách chạy

```bash
unzip mini-rag.zip && cd mini-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # Python 3.11+
uvicorn app.main:app --reload
```
Mở http://localhost:8000. Hệ thống nạp sẵn 9 tài liệu mẫu; bấm "Xóa tất cả" để bắt đầu từ đầu, rồi tải tệp `.txt` của bạn lên.
Chạy kiểm thử: `pytest` (60 test).

## 3. Cách hoạt động

**Inverted index bằng HashMap** (`app/inverted_index.py`). Mỗi từ trỏ tới các tài liệu chứa nó kèm số lần xuất hiện (tf):
```python
postings: dict[str, dict[int, int]]     # term -> {doc_id: tf}
# {"chỉ": {0: 1, 3: 1}, "mục": {0: 1, 3: 1}, "tf-idf": {1: 2, 3: 1}, ...}
```
Tra cứu một từ là O(1) (dict = bảng băm). Truy vấn nhiều từ chỉ duyệt posting list của chính các từ đó, không quét toàn bộ tài liệu.

**Chuẩn hóa và stop-word** (`app/tokenizer.py`): tách token bằng regex Unicode `[^\W_]+`, chuyển chữ thường, chuẩn hóa Unicode NFC **trước khi tách token** (để "ệ" gõ dạng dựng sẵn hay dạng tổ hợp đều khớp nhau; tài liệu và truy vấn đều được chuẩn hóa), chọn danh sách stop-word tiếng Anh hoặc tiếng Việt theo dấu hiệu ngôn ngữ, rồi bỏ token một ký tự (trừ chữ số). Nếu văn bản không đủ dấu hiệu để nhận diện ngôn ngữ, giữ nguyên từ thay vì xóa nhầm từ có nghĩa như "an". Ô "Tìm không phân biệt dấu" trên giao diện bật `fold=True` (gỡ dấu rồi so khớp: "chi muc nguoc" tìm được "chỉ mục ngược"); mặc định tắt để phân biệt "chỉ" với "chi". Câu hỏi và tài liệu đi qua cùng một hàm `tokenize` nên luôn được chuẩn hóa giống nhau.

**Xếp hạng TF-IDF** (`InvertedIndex.search`, `method="tfidf"`):
```
tf(t,d)  = 1 + ln(số lần t xuất hiện trong d)
idf(t)   = ln(1 + N / df(t))                 N = số tài liệu, df = số tài liệu chứa t
score(d) = Σ_t [tf(t,d)·idf(t)] · [tf(t,q)·idf(t)]  /  ‖d‖
‖d‖      = sqrt( Σ_t [tf(t,d)·idf(t)]² )     (chuẩn hóa độ dài kiểu cosine)
```
Từ hiếm có trọng số cao hơn từ phổ biến. Chia cho ‖d‖ để tài liệu dài không được lợi chỉ vì chứa nhiều từ. Hệ quả cần biết: nếu hai tài liệu cùng chứa đủ các từ khóa với tf như nhau, tài liệu ngắn hơn sẽ xếp trên.

**Kết quả theo tài liệu, preview và highlight** (`app/simple_engine.py`): mỗi tài liệu xuất hiện đúng một lần. Preview là đoạn quanh vị trí khớp đầu tiên. Highlight so khớp theo **từ đã chuẩn hóa**, nên truy vấn `ngược` vẫn tô sáng `NGƯỢC` trong văn bản gốc. Server trả preview dưới dạng `[[văn bản, có_khớp], ...]` và trình duyệt tự dựng thẻ `<mark>`, nên văn bản người dùng không bao giờ bị chèn vào HTML.

**Upload có báo cáo từng tệp** (`app/ingest.py`): mỗi tệp nhận một kết quả hiển thị ngay dưới khung tải lên: `added`, `replaced` (ghi đè tệp cùng tên), `warning`, `skipped` kèm lý do.
- Chỉ nhận `.txt`; tên tệp bị bỏ phần thư mục (`../x.txt` thành `x.txt`).
- Đọc UTF-8 (có hoặc không BOM) và UTF-16. Nếu không phải, thử Windows-1258 rồi Windows-1252 và báo `warning` để bạn kiểm tra dấu; không đọc được thì từ chối, không thay ký tự lỗi âm thầm.
- Từ chối tệp rỗng, tệp nhị phân, tệp quá 2 MB; mỗi phiên tối đa 100 tài liệu và 20 MB. Các hằng số nằm ở đầu `app/ingest.py`.

**Mỗi trình duyệt có không gian riêng** (`app/sessions.py`): cookie `sid` (HttpOnly) gắn với một bộ tài liệu và cài đặt riêng, khởi tạo từ 9 tài liệu mẫu. Người này không thấy hay xóa được tài liệu của người kia. Phiên không hoạt động sau 2 giờ bị xóa; tối đa 200 phiên cùng lúc (phiên dùng lâu nhất trước bị loại). Trạng thái nằm trong bộ nhớ tiến trình nên chạy **một worker** (mặc định của lệnh `uvicorn` ở trên); cần tắt cookie thì ứng dụng không giữ được tài liệu giữa các lần gọi.

**Tìm theo từng phím gõ** (`static/index.html`): debounce 200 ms; mỗi lần gõ mới sẽ hủy (`AbortController`) yêu cầu cũ, và kết quả của yêu cầu lỗi thời bị bỏ qua nên kết quả hiển thị luôn khớp với ô nhập hiện tại.

## 4. Đối chiếu yêu cầu với mã nguồn

| Yêu cầu của đề | Nơi thực hiện |
|---|---|
| Inverted Index từ đầu bằng HashMap | `app/inverted_index.py`: `InvertedIndex.postings`, `add()` |
| Chuẩn hóa văn bản | `app/tokenizer.py`: `normalize()`, `tokenize()` |
| Loại stop-word | `app/tokenizer.py`: `STOP_EN`, `STOP_VI` |
| Xếp hạng TF-IDF | `app/inverted_index.py`: `idf()`, `_compute_norms()`, `search(method="tfidf")` |
| Upload nhiều tệp `.txt` | `static/index.html` (chọn nhiều tệp hoặc kéo thả) và `POST /api/documents` |
| Danh sách tài liệu đã nạp | `GET /api/documents`, `DELETE /api/documents/{name}` |
| Truy vấn nhiều từ | `tokenize()` tách truy vấn, `search()` cộng điểm từng từ |
| Kết quả xếp hạng, gộp theo tài liệu | `MiniSearchEngine.search()` trong `app/simple_engine.py` |
| Preview và highlight từ khóa | `MiniSearchEngine._snippet()`, `_spans()`; phía trình duyệt: hàm `render()` |
| Hiển thị thời gian tìm | trường `time_ms` của `GET /api/search`, hiện ở góc phải phía trên kết quả |
| Tìm theo thời gian thực | debounce trong `static/index.html` |
| Trang chính không dùng embedding/reranker | `MiniSearchEngine` chỉ import `inverted_index` và `tokenizer`; test `test_main_search_never_touches_embedding_or_reranker` |

## 5. API của trang chính

`GET /api/search?q=mũ bảo hiểm&mode=tfidf&k=10` (mặc định `mode=tfidf`; `bm25` cũng chỉ dùng inverted index):
```json
{"mode": "tfidf", "time_ms": 0.6, "terms": ["mũ", "bảo", "hiểm"],
 "results": [{"doc": "giao-thong-an-toan-duong-bo.txt", "score": 0.5046, "matches": 11,
              "terms": [["mũ", 3], ["bảo", 4], ["hiểm", 4]],
              "snippet": [["… ", false], ["đi. Khi gặp biển báo, người lái cần nhận biết đúng nhóm biển cấm, biển nguy ", false], ["hiểm", true], [", biển hiệu lệnh và biển chỉ dẫn để xử lý phù hợp.\n\nĐội ", false], ...]}]}
```
`time_ms` đo thời gian chạy tìm kiếm trên server (tra index, chấm điểm, dựng preview), không gồm độ trễ mạng.
Quản lý tài liệu: `GET /api/documents` (danh sách), `POST /api/documents` (trả `{"documents": [...], "report": [{"name", "status", "message"}]}`), `DELETE /api/documents/{name}`, `DELETE /api/documents` (xóa tất cả). Cài đặt: `GET/PUT /api/settings` (`{"fold": true}`). `GET /healthz` dùng cho health check.
Các mode `vector`, `hybrid`, `hybrid+rerank` cũng dùng được ở `/api/search`; khi đó kết quả được gộp theo tài liệu (đoạn tốt nhất của mỗi tài liệu) và engine nâng cao được dựng ở lần gọi đầu tiên.

---

# 6. Mở rộng (bonus, không cần cho đề)

Trang `/advanced.html` (có nút quay về trang chính) giữ giao diện đầy đủ: chọn mode, hỏi đáp RAG, agent, chạy đánh giá. Backend của phần này chỉ được dựng khi bạn dùng đến, nên không ảnh hưởng trang chính.

| Mở rộng | Nội dung | File |
|---|---|---|
| BM25 | Công thức xếp hạng cải tiến, có bão hòa tf và chuẩn hóa độ dài | `app/inverted_index.py` |
| Chunking | Cắt tài liệu thành đoạn 60 từ, chồng lấp 15 từ | `app/chunker.py` |
| Vector search | Embedding và cosine similarity (mặc định bản băm offline; `EMBEDDER=st` dùng sentence-transformers) | `app/embeddings.py`, `app/retriever.py` |
| Hybrid | Gộp BM25 và vector bằng Reciprocal Rank Fusion | `app/retriever.py` |
| Reranker | Chấm lại top-20 (mặc định bản từ vựng offline; `RERANKER=ce` dùng cross-encoder) | `app/rerank.py` |
| RAG | Top-k đoạn đưa cho LLM, trả lời kèm trích dẫn `[n]` (Gemini nếu có `GEMINI_API_KEY`, nếu không thì bản trích câu offline) | `app/llm.py`, `app/rag.py` |
| Agent | Gemini function calling (`search_docs`, `read_doc`), tối đa 5 lượt gọi; bản offline chỉ tách câu hỏi theo "và/and" | `app/agent.py` |
| Đánh giá truy xuất | Recall@k, MRR, nDCG@k, độ trễ; cờ `--min-recall`, `--min-mrr` làm cổng chất lượng; hỗ trợ dữ liệu BEIR | `app/evaluation.py`, `app/beir.py` |
| Đánh giá câu trả lời | Độ phủ và độ hợp lệ trích dẫn, độ bám nguồn, LLM-as-judge (`--judge`) | `app/answer_eval.py` |
| Docker, CI | Container, GitHub Actions chạy test và các cổng chất lượng | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |

### Bật Gemini cho RAG, agent và LLM judge (có gói miễn phí)
```bash
pip install google-genai                    # hoặc: pip install -r requirements-ml.txt
export GEMINI_API_KEY=...                   # lấy key miễn phí ở Google AI Studio; PowerShell: $env:GEMINI_API_KEY="..."
export GEMINI_MODEL=gemini-3.8-flash        # tùy chọn (đây là giá trị mặc định)
uvicorn app.main:app --reload
```
- Có key thì RAG, agent và `--judge` dùng Gemini; không có thì chạy bản offline. Trang chính `/` không bao giờ gọi API.
- Gói miễn phí có giới hạn số yêu cầu; hạn mức theo từng model hiện trong AI Studio của bạn. Khi gặp lỗi (ví dụ 429), hệ thống tự dùng bản offline và hiển thị "(lỗi API, đang dùng bản offline)" cùng trường `llm_error`; `--judge` bỏ qua các lần gọi lỗi và in cảnh báo.
- Theo trang giá của Google, nội dung gửi qua gói miễn phí có thể được dùng để cải thiện sản phẩm của Google. Đừng gửi tài liệu nhạy cảm.
- Tên model thay đổi nhanh. Nếu `gemini-3.8-flash` không nằm trong hạn mức miễn phí của bạn, đặt `GEMINI_MODEL` sang model Flash khác (ví dụ `gemini-3.5-flash-lite`).

Lệnh cho phần mở rộng:
```bash
python -m app.evaluation -k 3                  # so sánh bm25 / tfidf / vector / hybrid / hybrid+rerank
python -m app.answer_eval                      # chất lượng câu trả lời
pip install -r requirements-ml.txt             # mô hình thật
python scripts/prepare_beir.py scifact         # tải dữ liệu có nhãn
EMBEDDER=st RERANKER=ce python -m app.evaluation --beir data/beir/scifact -k 10
docker compose up --build                      # hoặc: docker build --build-arg WITH_ML=1 -t mini-rag .
```
Endpoint nâng cao: `GET /api/search/chunks` (kết quả theo đoạn văn, mặc định hybrid), `POST /api/ask`, `POST /api/agent`, `GET /api/eval`.

**Giới hạn đã biết**
- Chưa có stemming ("bark" và "barks" là hai từ khác nhau).
- Bộ mẫu 9 tài liệu (khoảng 26 KB, 97 đoạn) quá nhỏ để so sánh các chế độ: bm25, tfidf, hybrid và hybrid+rerank đều đạt recall@3 = 1.0 và MRR = 1.0, riêng vector có MRR 0.944. So sánh thật cần dữ liệu có nhãn (BEIR hoặc dữ liệu của bạn).
- Embedding mặc định (băm) không có ngữ nghĩa; reranker mặc định không phải cross-encoder.
- Dữ liệu nằm trong bộ nhớ: khởi động lại server là mất tài liệu đã tải lên (và phải chạy một worker). Chưa có xác thực; phân tách người dùng chỉ dựa vào cookie phiên.
- Chỉ mục được dựng lại toàn bộ khi xóa hoặc ghi đè tệp (đủ nhanh cho quy mô nhỏ).

## Cấu trúc thư mục
```
app/    tokenizer.py, inverted_index.py, simple_engine.py   <- lõi của đề
        ingest.py (kiểm tra và giải mã tệp tải lên), sessions.py (không gian riêng mỗi trình duyệt)
        main.py (API + phục vụ trang web)
        chunker.py, embeddings.py, retriever.py, rerank.py, llm.py, rag.py, agent.py,
        evaluation.py, answer_eval.py, beir.py               <- phần mở rộng
static/ index.html (trang chính), advanced.html (bonus)
data/   sample/*.txt, eval.json, qa.json
tests/  test_core.py, test_extended.py, test_simple.py, test_ingest.py, test_gemini.py
scripts/prepare_beir.py
```
