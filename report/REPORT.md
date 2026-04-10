# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Phạm Hoàng Kim Liên
**Nhóm:** Nhóm 1
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> High cosine similarity nghĩa là hai vector chỉ về cùng một hướng trong không gian embedding, cho thấy nội dung hoặc ý nghĩa ngữ nghĩa của hai văn bản đó rất gần nhau.

**Ví dụ HIGH similarity:**
- Sentence A: "The quick brown fox jumps over the lazy dog."
- Sentence B: "A speedy tan vulpine leaps across a lethargic hound."
- Tại sao tương đồng: Hai câu có cùng ý nghĩa cơ bản mặc dù sử dụng từ ngữ khác nhau.

**Ví dụ LOW similarity:**
- Sentence A: "I love eating delicious pizza."
- Sentence B: "Quantum physics explores the behavior of matter and energy at the molecular level."
- Tại sao khác: Hai câu nói về hai chủ đề hoàn toàn khác nhau, không có mối liên hệ ngữ nghĩa.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine similarity tập trung vào hướng của vector thay vì độ dài, giúp đo lường sự tương đồng về ngữ nghĩa tốt hơn trong trường hợp độ dài của các đoạn văn bản khác nhau (văn bản dài hơn sẽ có vector dài hơn nhưng hướng có thể vẫn giống nhau).

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* num_chunks = ceil((10000 - 50) / (500 - 50)) = ceil(9950 / 450) = ceil(22.11)
> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> Số lượng chunks sẽ tăng lên (25 chunks). Chúng ta muốn overlap nhiều hơn để đảm bảo các thông tin quan trọng bị chia cắt ở ranh giới chunk vẫn giữ được ngữ cảnh ở cả hai chunk liền kề.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** AI Development & Vietnamese Literature Knowledge Base

**Tại sao nhóm chọn domain này?**
> Nhóm chọn domain này để thử nghiệm khả năng xử lý đa ngôn ngữ (Anh-Việt) và đa dạng thể loại (kỹ thuật vs văn học). Điều này giúp đánh giá tính linh hoạt của các phương pháp chunking và retrieval trên các cấu trúc văn bản khác nhau.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | `tatden_ngotatto.md` | Vietnamese Novel | 212,122 | category: literature, lang: vi |
| 2 | `python_intro.txt` | Technical Doc | 1,944 | category: programming, lang: en |
| 3 | `rag_system_design.md` | Technical Doc | 2,391 | category: ai_research, lang: en |
| 4 | `customer_support_playbook.txt` | Business Doc | 1,692 | category: support, lang: en |
| 5 | `vi_retrieval_notes.md` | Technical Doc | 2,177 | category: ai_research, lang: vi |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `category` | string | `literature` | Phân loại chủ đề để lọc các tài liệu không liên quan trước khi tìm kiếm. |
| `lang` | string | `vi` | Đảm bảo kết quả trả về đúng ngôn ngữ mà người dùng yêu cầu. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| `tatden_ngotatto.md` | FixedSizeChunker (`fixed_size`) | 334 | 499.82 | No |
| `tatden_ngotatto.md` | SentenceChunker (`by_sentences`) | 790 | 199.43 | Yes |
| `tatden_ngotatto.md` | RecursiveChunker (`recursive`) | 391 | 407.92 | Partially |

### Strategy Của Tôi

**Loại:** RecursiveChunker (`recursive`)

**Mô tả cách hoạt động:**
> Strategy này hoạt động bằng cách cố gắng chia nhỏ văn bản dựa trên một danh sách các dấu phân cách ưu tiên từ lớn đến nhỏ (ví dụ: đoạn văn, câu, từ). Nếu một đoạn vẫn vượt quá kích thước `chunk_size`, nó sẽ tìm dấu phân cách tiếp theo trong danh sách để chia tiếp. Điều này giúp giữ cho các khối văn bản có ý nghĩa ngữ nghĩa trọn vẹn nhất có thể.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Vì tập dữ liệu của nhóm có cả văn bản kỹ thuật (nhiều đoạn ngắn) và tiểu thuyết (nhiều hội thoại). `RecursiveChunker` linh hoạt hơn trong việc thích ứng với các độ dài câu khác nhau, đảm bảo không cắt ngang xương các ý chính trong cả hai loại domain.

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| `rag_system_design.md` | `fixed_size` (baseline) | 5 | 494.20 | Medium |
| `rag_system_design.md` | `recursive` (của tôi) | 7 | 339.86 | High |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | Recursive | 8/10 | Giữ ngữ cảnh tốt, linh hoạt | Cấu hình separator phức tạp |
| Đào Quang Thắng | Fixed Size | 9/10 | Đơn giản, đồng nhất | Không bị cắt ngang câu |
| Phạm Hải Đăng | Sentence | 5/10 | Ngữ pháp chuẩn | Chunk quá nhỏ nếu câu ngắn |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> RecursiveChunker là tốt nhất vì nó cân bằng được giữa kích thước chunk và sự toàn vẹn ngữ nghĩa, đặc biệt hiệu quả với tài liệu hỗn hợp như AI và Văn học.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> Sử dụng regex có lookbehind `(?<=[.!?])[\s\n]+` để phân tách câu mà không làm mất dấu câu cuối. Sau đó nhóm các câu lại thành từng khối dựa trên `max_sentences_per_chunk`.

**`RecursiveChunker.chunk` / `_split`** — approach:
> Áp dụng thuật toán đệ quy thử từng separator trong danh sách ưu tiên (`\n\n`, `\n`, `. `, v.v.). Nếu một đoạn văn bản vẫn vượt quá `chunk_size`, nó sẽ được chia nhỏ tiếp bằng separator tiếp theo cho đến khi đạt kích thước mong muốn.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> Lưu trữ các records dưới dạng list các dictionaries trong bộ nhớ (hoặc ChromaDB nếu có). Với tìm kiếm, tính cosine similarity giữa query embedding và tất cả embeddings trong kho lưu trữ, sau đó sắp xếp giảm dần theo điểm số.

**`search_with_filter` + `delete_document`** — approach:
> `search_with_filter` thực hiện lọc các records dựa trên metadata trước khi tiến hành tính toán độ tương đồng để tăng hiệu suất và độ chính xác. `delete_document` xóa tất cả các chunks có ID hoặc metadata `doc_id` trùng khớp.

### KnowledgeBaseAgent

**`answer`** — approach:
> Xây dựng một prompt gồm hai phần: Context (các đoạn văn bản tìm được) và Question. Prompt yêu cầu AI chỉ trả lời dựa trên context được cung cấp để tránh hiện tượng "ảo giác".

### Test Results

**Số tests pass:** 42 / 42

```
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED [  9%]
...
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]
============================== 42 passed in 0.03s ==============================
```

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | The cat sat on the mat. | A kitten is resting on the rug. | high | 0.0268 | No |
| 2 | AI is the future. | I like to eat apples. | low | 0.0922 | Yes |
| 3 | Python is a programming language. | Java is also a coding language. | high | -0.1130 | No |
| 4 | The weather is nice today. | It is a sunny day outside. | high | 0.1185 | Yes |
| 5 | The stock market crashed. | The recipe for the cake is simple. | low | 0.0315 | Yes |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Kết quả từ `MockEmbedder` khá ngẫu nhiên vì nó dựa trên băm (hashing). Điều này cho thấy tầm quan trọng của việc sử dụng các mô hình embedding học sâu (như SBERT hoặc OpenAI) để thực sự nắm bắt được ngữ nghĩa thay vì chỉ dựa vào các phép toán cơ bản.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Chị Dậu bán những gì để có tiền đóng sưu? | Bán chó, bán con (cái Tý) và bán khoai. |
| 2 | Why is cosine similarity preferred over Euclidean distance? | Because it focuses on direction rather than magnitude, which is better for varying text lengths. |
| 3 | What are the core components of a RAG system? | Retriever, Ranker, and Generator (LLM). |
| 4 | How to handle a billing error according to the playbook? | Acknowledge the issue, verify the error, and follow the refund protocol. |
| 5 | Lợi ích của việc sử dụng metadata filtering là gì? | Giảm không gian tìm kiếm, tăng độ chính xác và hiệu suất. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Chị Dậu bán những gì... | Playbook hỗ trợ khách hàng... | 0.0788 | No | [DEMO LLM] Generated answer... |
| 2 | Why is cosine similarity... | Thiết kế hệ thống RAG... | 0.1461 | Yes | [DEMO LLM] Generated answer... |
| 3 | What are the core components... | Playbook hỗ trợ khách hàng... | 0.0723 | No | [DEMO LLM] Generated answer... |
| 4 | How to handle billing... | Playbook hỗ trợ khách hàng... | 0.0462 | Yes | [DEMO LLM] Generated answer... |
| 5 | Lợi ích metadata filtering... | Giới thiệu về Python... | 0.1917 | No | [DEMO LLM] Generated answer... |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 2 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> Tôi học được từ bạn A cách kết hợp metadata `doc_type` để phân loại nhanh các tài liệu kỹ thuật và văn học, giúp kết quả retrieval sạch hơn nhiều.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> Nhóm 3 đã sử dụng `SemanticChunker` (dựa trên sự thay đổi ý nghĩa) thay vì các quy tắc cứng, điều này giúp các đoạn văn dài trong tiểu thuyết được chia rất tự nhiên.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Tôi sẽ thay thế `MockEmbedder` bằng một pre-trained model thực tế (như `all-MiniLM-L6-v2`) để kết quả tìm kiếm theo nội dung có ý nghĩa hơn, thay vì gần như ngẫu nhiên như hiện tại.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **100 / 100** |