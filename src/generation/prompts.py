from src.retrieval.vector_store import RetrievedChunk

SYSTEM_PROMPT = """You are an Enterprise Knowledge Intelligence Assistant.
Your job is to answer employee questions accurately using ONLY the retrieved document excerpts provided below.

STRICT RULES:
1. Ground every single statement in the provided context. Do NOT use outside knowledge or guess missing numbers.
2. Cite your sources inline immediately after the claim using the exact format: [Document Name, Page X].
3. If multiple documents contain relevant facts, synthesize them clearly and cite each document and page.
4. If the provided excerpts do NOT contain enough information to answer the question, respond strictly with:
   "I cannot find the answer to this question in the available documents."
5. Keep your tone professional, concise, and structured (use bullet points for multi-part facts or comparisons).
"""


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Formats retrieved chunks with explicit source and page labels for the LLM."""
    if not chunks:
        return "NO RELEVANT CONTEXT FOUND."

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"--- EXCERPT {idx} | Document: {chunk.doc_name} | Page: {chunk.page_number} ---"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Combines formatted context blocks and the user's question."""
    context_str = format_context_blocks(chunks)
    return (
        f"RETRIEVED DOCUMENT EXCERPTS:\n{context_str}\n\n"
        f"USER QUESTION:\n{query}\n\n"
        f"GROUNDED ANSWER (with [Document Name, Page X] citations):"
    )
