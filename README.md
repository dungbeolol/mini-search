# Mini Search Engine (Local Files)

Ứng dụng web nạp nhiều tệp `.txt`, lập chỉ mục ngược bằng HashMap tự viết và xếp hạng kết quả bằng TF-IDF, tìm kiếm theo từng phím gõ.

> **Trạng thái: tuần 2/5.** Tuần 1: phần lõi theo đề (inverted index, TF-IDF, giao diện, upload). Tuần 2: thêm BM25, chunking và đánh giá truy xuất. Các tuần sau: vector search, hybrid, RAG và đóng gói (xem mục "Lộ trình").

## 1. Yêu cầu của đề

- **Thuật toán:** tự xây Inverted Index bằng HashMap (có chuẩn hóa văn bản và loại stop-word), xếp hạng bằng TF-IDF.
- **Sản phẩm:** giao diện sạch cho phép upload nhiều tệp `.txt`, tìm truy vấn nhiều từ, xem kết quả xếp hạng có preview và highlight từ khóa, hiển thị thời gian tìm.

## 2. Cách chạy

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # Python 3.11+
uvicorn app.main:app --reload
```

Mở http://localhost:8000. Hệ thống nạp sẵn 9 tài liệu mẫu; bấm "Xóa tất cả" để bắt đầu từ đầu, rồi tải tệp `.txt` của bạn lên.
Chạy kiểm thử: `pytest`. So sánh BM25 và TF-IDF: `python -m app.evaluation -k 3` (xem mục 6).

## 3. Cách hoạt động

**Inverted index bằng HashMap** (`app/inverted_index.py`). Mỗi từ trỏ tới các tài liệu chứa nó kèm số lần xuất hiện (tf):

```python
postings: dict[str, dict[int, int]]     # term -> {doc_id: tf}
```

Tra cứu một từ là O(1) (dict = bảng băm). Truy vấn nhiều từ chỉ duyệt posting list của chính các từ đó, không quét toàn bộ tài liệu.

**Chuẩn hóa và stop-word** (`app/tokenizer.py`): tách token bằng regex Unicode `[^\W_]+`, chuyển chữ thường, chuẩn hóa Unicode NFC **trước khi tách token** (để "ệ" gõ dạng dựng sẵn hay dạng tổ hợp đều khớp nhau; tài liệu và truy vấn đều đi qua cùng một hàm `tokenize`), loại stop-word tiếng Anh và tiếng Việt, bỏ token một ký tự (trừ chữ số). Ô "Tìm không phân biệt dấu" bật `fold=True` (gỡ dấu rồi so khớp: "chi muc nguoc" tìm được "chỉ mục ngược"); mặc định tắt để phân biệt "chỉ" với "chi".

**Xếp hạng TF-IDF** (`InvertedIndex.search`):

```
tf(t,d)  = 1 + ln(số lần t xuất hiện trong d)
idf(t)   = ln(1 + N / df(t))                 N = số tài liệu, df = số tài liệu chứa t
score(d) = Σ_t [tf(t,d)·idf(t)] · [tf(t,q)·idf(t)]  /  ‖d‖
‖d‖      = sqrt( Σ_t [tf(t,d)·idf(t)]² )     (chuẩn hóa độ dài kiểu cosine)
```

Từ hiếm có trọng số cao hơn từ phổ biến. Chia cho ‖d‖ để tài liệu dài không được lợi chỉ vì chứa nhiều từ. Hệ quả: nếu hai tài liệu cùng chứa đủ các từ khóa với tf như nhau, tài liệu ngắn hơn xếp trên.

**BM25** (`InvertedIndex.search(method="bm25")`, tuần 2). Cùng inverted index, công thức xếp hạng cải tiến:

```
idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
score(d) = Σ_t idf(t) · tf·(k1 + 1) / ( tf + k1·(1 - b + b·|d| / avgdl) )      k1 = 1.5, b = 0.75
```

Khác TF-IDF ở hai điểm: tf **bão hòa** (lần xuất hiện thứ hai, thứ ba cộng ít điểm hơn lần đầu) và độ dài tài liệu được so với độ dài trung bình `avgdl` nên tài liệu dài bị phạt. Hai tính chất này được kiểm tra trong `tests/test_core.py` (`test_bm25_saturates_term_frequency`, `test_bm25_penalizes_long_documents`).

**Chunking** (`app/chunker.py`, `app/retriever.py`, tuần 2). `split_words` cắt tài liệu thành đoạn 60 từ, chồng lấp 15 từ để câu nằm giữa hai đoạn vẫn tìm được. `Retriever` lập chỉ mục từng đoạn bằng chính `InvertedIndex` và trả kết quả theo đoạn; trang chính vẫn tìm theo tài liệu và không dùng lớp này.

Ví dụ tính tay (N = 3, truy vấn `chỉ mục`, idf = ln(1 + 3/2) = 0,916) được kiểm tra trong `tests/test_core.py::test_worked_example_in_report`.

**Kết quả theo tài liệu, preview và highlight** (`app/simple_engine.py`): mỗi tài liệu xuất hiện đúng một lần. Preview là đoạn quanh vị trí khớp đầu tiên. Highlight so khớp theo **từ đã chuẩn hóa**, nên truy vấn `ngược` vẫn tô sáng `NGƯỢC` trong văn bản gốc. Server trả preview dạng `[[văn bản, có_khớp], ...]` và trình duyệt tự dựng thẻ `<mark>`, nên văn bản người dùng không bao giờ bị chèn vào HTML.

**Upload có báo cáo từng tệp** (`app/ingest.py`): mỗi tệp nhận một kết quả hiển thị ngay dưới khung tải lên: `added`, `replaced` (ghi đè tệp cùng tên), `warning`, `skipped` kèm lý do.
- Chỉ nhận `.txt`; tên tệp bị bỏ phần thư mục (`../x.txt` thành `x.txt`).
- Đọc UTF-8 (có hoặc không BOM) và UTF-16. Nếu không phải, thử Windows-1258 rồi Windows-1252 và báo `warning`; không đọc được thì từ chối, không thay ký tự lỗi âm thầm.
- Từ chối tệp rỗng, tệp nhị phân, tệp quá 2 MB; mỗi phiên tối đa 100 tài liệu và 20 MB. Các hằng số nằm ở đầu `app/ingest.py`.

**Mỗi trình duyệt có không gian riêng** (`app/sessions.py`): cookie `sid` (HttpOnly) gắn với một bộ tài liệu và cài đặt riêng, khởi tạo từ 9 tài liệu mẫu. Phiên không hoạt động sau 2 giờ bị xóa; tối đa 200 phiên cùng lúc (phiên dùng lâu nhất trước bị loại). Trạng thái nằm trong bộ nhớ tiến trình nên chạy **một worker**.

**Tìm theo từng phím gõ** (`static/index.html`): debounce 200 ms; mỗi lần gõ mới sẽ hủy (`AbortController`) yêu cầu cũ, và kết quả của yêu cầu lỗi thời bị bỏ qua nên kết quả hiển thị luôn khớp với ô nhập hiện tại.

## 4. Đối chiếu yêu cầu với mã nguồn

| Yêu cầu của đề | Nơi thực hiện |
|---|---|
| Inverted Index từ đầu bằng HashMap | `app/inverted_index.py`: `InvertedIndex.postings`, `add()` |
| Chuẩn hóa văn bản | `app/tokenizer.py`: `normalize()`, `tokenize()` |
| Loại stop-word | `app/tokenizer.py`: `STOP` |
| Xếp hạng TF-IDF | `app/inverted_index.py`: `idf()`, `_compute_norms()`, `search()` |
| Upload nhiều tệp `.txt` | `static/index.html` (chọn nhiều tệp hoặc kéo thả) và `POST /api/documents` |
| Danh sách tài liệu đã nạp | `GET /api/documents`, `DELETE /api/documents/{name}` |
| Truy vấn nhiều từ | `tokenize()` tách truy vấn, `search()` cộng điểm từng từ |
| Kết quả xếp hạng, gộp theo tài liệu | `MiniSearchEngine.search()` trong `app/simple_engine.py` |
| Preview và highlight từ khóa | `MiniSearchEngine._snippet()`, `_spans()`; phía trình duyệt: hàm `render()` |
| Hiển thị thời gian tìm | trường `time_ms` của `GET /api/search` |
| Tìm theo thời gian thực | debounce trong `static/index.html` |

## 5. API

`GET /api/search?q=chỉ mục ngược&k=10&mode=tfidf` (`mode` là `tfidf`, mặc định, hoặc `bm25`; mode khác trả lỗi 400):

```json
{"mode": "tfidf", "time_ms": 0.609, "terms": ["chỉ", "mục", "ngược"],
 "results": [{"doc": "rag-va-llm.txt", "score": 0.6478, "matches": 3,
              "terms": [["chỉ", 1], ["mục", 1], ["ngược", 1]],
              "snippet": [["… văn liên quan ... dùng ", false], ["chỉ", true], [" ", false], ["mục", true]]}]}
```

`time_ms` đo thời gian chạy tìm kiếm trên server (tra index, chấm điểm, dựng preview), không gồm độ trễ mạng.
Quản lý tài liệu: `GET /api/documents`, `POST /api/documents` (trả `{"documents": [...], "report": [{"name", "status", "message"}]}`), `DELETE /api/documents/{name}`, `DELETE /api/documents`. Cài đặt: `GET/PUT /api/settings` (`{"fold": true}`). `GET /healthz` dùng cho health check. Swagger: http://localhost:8000/docs.

Tuần 2 thêm: `GET /api/search/chunks?q=...&mode=bm25&k=5` (kết quả theo đoạn văn) và `GET /api/eval` (đánh giá truy xuất trên tài liệu của phiên hiện tại). `GET /api/documents` trả thêm số đoạn (`chunks`) của mỗi tài liệu.

## 6. Đánh giá truy xuất (tuần 2)

`python -m app.evaluation -k 3` nạp 9 tài liệu mẫu, chạy 9 truy vấn trong `data/eval.json` (mỗi truy vấn có tài liệu đúng) và in Recall@k, MRR, nDCG@k, độ trễ:

| mode | recall@3 | mrr | ndcg@3 | ms/query |
|---|---|---|---|---|
| bm25 | 1.0 | 0.944 | 0.959 | ~0.04 |
| tfidf | 1.0 | 0.944 | 0.959 | ~0.05 |

Hai chế độ đạt điểm như nhau vì bộ mẫu quá nhỏ (9 tài liệu), nên **chưa kết luận được chế độ nào tốt hơn**; sự khác nhau về công thức được kiểm chứng bằng các test đơn vị ở trên. Cổng chất lượng cho CI: thêm `--min-recall 0.8 --min-mrr 0.8 --gate-mode bm25`, lệnh trả mã thoát 1 nếu điểm thấp hơn ngưỡng.

## 7. Giới hạn đã biết

- Bộ dữ liệu đánh giá chỉ có 9 tài liệu và 9 truy vấn; cần dữ liệu có nhãn lớn hơn để so sánh các chế độ.
- Chưa có stemming ("bark" và "barks" là hai từ khác nhau).
- Dữ liệu nằm trong bộ nhớ: khởi động lại server là mất tài liệu đã tải lên (và phải chạy một worker). Chưa có xác thực; phân tách người dùng chỉ dựa vào cookie phiên.
- Chỉ mục được dựng lại toàn bộ khi xóa hoặc ghi đè tệp (đủ nhanh cho quy mô nhỏ).

## 8. Lộ trình

| Tuần | Nội dung |
|---|---|
| 1 | Lõi theo đề: inverted index, chuẩn hóa, TF-IDF, giao diện, upload, phiên làm việc |
| 2 | BM25, chunking, đánh giá truy xuất (Recall@k, MRR, nDCG@k) (**bản này**) |
| 3 | Vector search, hybrid (RRF), reranker |
| 4 | Hỏi đáp RAG có trích dẫn, agent, đánh giá câu trả lời |
| 5 | Docker, CI, đánh giá trên BEIR, báo cáo cuối |

## Cấu trúc thư mục

```
app/    tokenizer.py, inverted_index.py, simple_engine.py   <- lõi của đề
        chunker.py, retriever.py, evaluation.py             <- tuần 2: BM25, chunking, đánh giá
        ingest.py (kiểm tra và giải mã tệp tải lên), sessions.py (không gian riêng mỗi trình duyệt)
        main.py (API + phục vụ trang web)
static/ index.html
data/   sample/*.txt, eval.json
tests/  test_core.py, test_simple.py, test_ingest.py, helpers.py
```
