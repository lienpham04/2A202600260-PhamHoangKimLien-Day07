from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        results = self.store.search(question, top_k=top_k)
        
        if not results:
            return self.llm_fn(f"Question: {question}\n\nNo context found.")
            
        context_parts = []
        for i, res in enumerate(results):
            context_parts.append(f"Source {i+1}:\n{res['content']}")
            
        context = "\n\n".join(context_parts)
        prompt = (
            f"Use the following pieces of context to answer the question at the end.\n"
            f"If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
            f"{context}\n\n"
            f"Question: {question}\n"
            f"Helpful Answer:"
        )
        return self.llm_fn(prompt)
