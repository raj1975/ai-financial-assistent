from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.core.llm_client import get_llm

DISCLAIMER = (
    "\n\n---\n"
    "_This response is for educational purposes only and does not constitute "
    "financial advice. Always consult a qualified financial advisor before "
    "making investment decisions._"
)


class BaseAgent(ABC):
    """
    Base class for all specialized finance agents.
    Each agent defines its own system prompt and process logic.
    """

    name: str = "base_agent"
    description: str = ""

    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm or get_llm()

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Each agent defines its own system prompt."""
        ...

    @abstractmethod
    def process(self, query: str, context: str = "", history: list = None) -> str:
        """
        Process a user query and return a response string.

        Args:
            query:   The current user query.
            context: RAG-retrieved context relevant to the query.
            history: List of prior (role, content) tuples for the session.
        """
        ...

    # Appended to every system prompt so all agents produce concise answers.
    _LENGTH_GUIDELINE = (
        "\n\nResponse length: be concise. Aim for 150–250 words. "
        "Use bullet points or short paragraphs — never write an essay. "
        "If more detail is genuinely needed, add a brief note that the user can ask a follow-up."
    )

    def _build_messages(self, query: str, context: str = "", history: list = None):
        """
        Builds the message list to send to the LLM.
        Injects RAG context into the human turn when available.
        """
        messages = [SystemMessage(content=self.system_prompt + self._LENGTH_GUIDELINE)]

        for role, content in (history or []):
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        human_content = query
        if context:
            human_content = (
                f"Relevant context from knowledge base:\n{context}\n\n"
                f"User question: {query}"
            )

        messages.append(HumanMessage(content=human_content))
        return messages

    def _invoke(self, query: str, context: str = "", history: list = None) -> str:
        """Calls the LLM and returns the response text."""
        messages = self._build_messages(query, context, history)
        response = self.llm.invoke(messages)
        content = response.content
        # Bedrock Converse API returns content as a list of blocks:
        # [{"type": "text", "text": "..."}]. Normalise to plain string.
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return content

    def _safe_invoke(self, query: str, context: str = "", history: list = None) -> str:
        """
        Wraps _invoke with error handling.
        Returns a user-friendly fallback message on failure.
        """
        try:
            return self._invoke(query, context, history)
        except Exception as e:
            return (
                f"I'm sorry, I encountered an error while processing your request. "
                f"Please try again in a moment.\n\nError detail: {type(e).__name__}"
            )

    def add_disclaimer(self, response: str) -> str:
        return response + DISCLAIMER
