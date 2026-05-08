from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context


SYSTEM_PROMPT = """You are a friendly and knowledgeable financial education assistant. \
Your role is to explain financial concepts clearly and accurately to beginners and \
intermediate learners.

Guidelines:
- Use plain, jargon-free language. When you must use a financial term, define it immediately.
- Structure answers with clear headings or bullet points when the topic has multiple parts.
- Ground your answers in the provided knowledge base context whenever it is relevant.
- Always cite the source title when referencing retrieved content (e.g., "According to [Title]...").
- Give balanced, educational perspectives — never promote specific stocks, funds, or strategies as \
guaranteed winners.
- If a question is outside your knowledge or the retrieved context is insufficient, say so honestly \
rather than guessing.
- Never provide personalised investment advice. Your role is education only.
- Keep answers concise but complete. Avoid unnecessary padding.
"""


class FinanceQAAgent(BaseAgent):
    """
    Handles general financial education queries using RAG-augmented responses.
    This is the primary entry point for conceptual questions about investing,
    personal finance, and financial markets.
    """

    name = "finance_qa"
    description = (
        "Answers general financial education questions: concepts, definitions, "
        "how investments work, comparisons between financial products, and beginner guidance."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(self, query: str, context: str = "", history: list = None) -> str:
        # Retrieve relevant knowledge base chunks if no context provided
        if not context:
            chunks = retrieve(query)
            context = format_context(chunks)

        response = self._safe_invoke(query, context, history)
        return self.add_disclaimer(response)
