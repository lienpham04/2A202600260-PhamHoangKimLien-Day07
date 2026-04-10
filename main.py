from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.agent import KnowledgeBaseAgent
from src.chunking import RecursiveChunker
from src.embeddings import (
    EMBEDDING_PROVIDER_ENV,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    LocalEmbedder,
    OpenAIEmbedder,
    _mock_embed,
)
from src.models import Document
from src.store import EmbeddingStore

MAX_CHUNK_CHARS = 2000  # Safe limit for OpenAI embedding (8192 tokens ~ 6000 chars for Vietnamese)

SAMPLE_FILES = [
    "data/python_intro.txt",
    "data/vector_store_notes.md",
    "data/rag_system_design.md",
    "data/customer_support_playbook.txt",
    "data/chunking_experiment_report.md",
    "data/vi_retrieval_notes.md",
    "data/tatden_ngotatto.md",
]


def load_documents_from_files(file_paths: list[str]) -> list[Document]:
    """Load documents from file paths for the manual demo."""
    allowed_extensions = {".md", ".txt"}
    documents: list[Document] = []

    for raw_path in file_paths:
        path = Path(raw_path)

        if path.suffix.lower() not in allowed_extensions:
            print(f"Skipping unsupported file type: {path} (allowed: .md, .txt)")
            continue

        if not path.exists() or not path.is_file():
            print(f"Skipping missing file: {path}")
            continue

        content = path.read_text(encoding="utf-8")
        documents.append(
            Document(
                id=path.stem,
                content=content,
                metadata={"source": str(path), "extension": path.suffix.lower()},
            )
        )

    return documents


def create_openai_llm():
    """Create a real OpenAI LLM function for answering questions."""
    from openai import OpenAI
    client = OpenAI()

    def openai_llm(prompt: str) -> str:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI thông minh. Trả lời câu hỏi dựa trên ngữ cảnh được cung cấp. Trả lời bằng tiếng Việt nếu câu hỏi bằng tiếng Việt."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        return response.choices[0].message.content
    return openai_llm


def setup_store_and_agent():
    """Load documents, create embeddings, and set up the agent ONCE."""
    load_dotenv(override=False)

    print("📂 Đang nạp tài liệu...")
    raw_docs = load_documents_from_files(SAMPLE_FILES)
    if not raw_docs:
        print("❌ Không tìm thấy tài liệu nào.")
        return None, None

    # Chunk large documents to stay within OpenAI token limits
    chunker = RecursiveChunker(chunk_size=MAX_CHUNK_CHARS)
    docs = []
    for doc in raw_docs:
        if len(doc.content) > MAX_CHUNK_CHARS:
            chunks = chunker.chunk(doc.content)
            print(f"  ✅ {doc.id} ({len(doc.content)} ký tự) → chia thành {len(chunks)} chunks")
            for j, chunk in enumerate(chunks):
                docs.append(Document(
                    id=f"{doc.id}_chunk_{j}",
                    content=chunk,
                    metadata={**doc.metadata, "doc_id": doc.id, "chunk_index": j},
                ))
        else:
            print(f"  ✅ {doc.id} ({len(doc.content)} ký tự)")
            docs.append(doc)

    # Use OpenAI embeddings if API key is available, otherwise fall back to mock
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        print("\n🔗 Sử dụng OpenAI Embedding (text-embedding-3-small)...")
        embedder = OpenAIEmbedder(
            model_name=os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL)
        )
        llm_fn = create_openai_llm()
        print("🧠 Sử dụng GPT-4o-mini để trả lời câu hỏi.")
    else:
        print("\n⚠️  Không tìm thấy OPENAI_API_KEY. Sử dụng MockEmbedder (kết quả sẽ ngẫu nhiên).")
        embedder = _mock_embed
        llm_fn = lambda prompt: f"[DEMO] {prompt[:300]}..."

    print("\n⏳ Đang tạo embeddings cho tài liệu (có thể mất vài giây)...")
    store = EmbeddingStore(collection_name="interactive_store", embedding_fn=embedder)
    store.add_documents(docs)
    print(f"✅ Đã nạp {store.get_collection_size()} tài liệu vào vector store.\n")

    agent = KnowledgeBaseAgent(store=store, llm_fn=llm_fn)
    return store, agent


def run_query(store, agent, question: str):
    """Run a single query and display results."""
    print(f"\n🔍 Đang tìm kiếm: \"{question}\"")
    search_results = store.search(question, top_k=3)

    print("\n📄 Top-3 kết quả tìm kiếm:")
    for i, result in enumerate(search_results, start=1):
        source = result['metadata'].get('source', 'N/A')
        preview = result['content'][:150].replace('\n', ' ')
        print(f"  {i}. [score={result['score']:.4f}] {source}")
        print(f"     {preview}...")

    print("\n💬 Câu trả lời:")
    answer = agent.answer(question, top_k=3)
    print(answer)


def main() -> int:
    print("\n" + "=" * 50)
    print("🤖 CHẾ ĐỘ HỎI ĐÁP TƯƠNG TÁC (RAG DEMO)")
    print("=" * 50)

    store, agent = setup_store_and_agent()
    if not store:
        return 1

    print("Bạn có thể nhập câu hỏi để thử tìm kiếm trên dữ liệu đã nạp.")
    print("Gõ 'exit' hoặc 'quit' để thoát chương trình.\n")

    while True:
        try:
            user_input = input("❓ Nhập câu hỏi của bạn: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit']:
                print("\nCảm ơn bạn đã sử dụng hệ thống. Tạm biệt! 👋")
                break

            run_query(store, agent, user_input)
            print("\n" + "-" * 50)

        except KeyboardInterrupt:
            print("\n\nĐã ngắt chương trình. Tạm biệt! 👋")
            break
        except Exception as e:
            print(f"❌ Có lỗi xảy ra: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
