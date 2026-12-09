"""
Support service for handling customer support requests.

This module provides the main business logic for processing support queries,
managing agent workflows, and collecting document citations.
"""
import logging
from pathlib import Path

from src.core.config import ApplicationSettings
from src.core.database import SupportDatabase
from src.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)

SUPPORT_SKILL_NAME = "support-resolution"
SUPPORT_SKILL_STATE_PATH = "/skills/support-resolution/SKILL.md"


def extract_message_text(message) -> str:
    """Extract plain text from an agent message."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            item.get("text", "") for item in content if isinstance(item, dict)
        ).strip()
    return str(content).strip()


class SupportRequestService:
    """
    Main service for handling support requests through AI agents.

    This service orchestrates:
    - Agent invocation with proper configuration
    - Retrieval citation tracking
    - Response style preferences
    """

    def __init__(
        self,
        settings: ApplicationSettings,
        database: SupportDatabase,
        vector_store: VectorStoreService,
        agent
    ):
        """
        Initialize support service.

        Args:
            settings: Application configuration
            database: Database instance
            vector_store: Vector store service
            agent: LangGraph agent instance
        """
        self.settings = settings
        self.database = database
        self.vector_store = vector_store
        self.agent = agent
        skill_path = (
            Path(__file__).resolve().parents[2]
            / "skills"
            / "support-resolution"
            / "SKILL.md"
        )
        try:
            self._skill_files = {
                SUPPORT_SKILL_STATE_PATH: {
                    "content": skill_path.read_text(encoding="utf-8"),
                    "encoding": "utf-8",
                }
            }
        except OSError as exc:
            raise RuntimeError(f"Could not load support policy skill: {skill_path}") from exc

    @staticmethod
    def _create_trace_config(conversation_id: str, run_name: str, **metadata) -> dict:
        """
        Create configuration for LangSmith tracing.

        Args:
            conversation_id: Conversation ID for thread tracking
            run_name: Name for this run in traces
            **metadata: Additional metadata for trace

        Returns:
            Configuration dict for agent invocation
        """
        return {
            "configurable": {"thread_id": conversation_id},
            "metadata": {
                "application": "customer-support-copilot",
                "conversation_id": conversation_id,
                **metadata,
            },
            "tags": ["customer-support-copilot", "local-learning"],
            "run_name": run_name,
        }

    def _build_agent_prompt(self, query: str, staff_id: str) -> str:
        """
        Build the prompt to send to the agent.

        Args:
            query: User's support query
            staff_id: Staff member ID for preference lookup

        Returns:
            Formatted prompt string
        """
        response_style = self.database.get_staff_preference(staff_id)
        return (
            f"Support staff response style: {response_style}.\n"
            f"<support_request>\n{query}\n</support_request>"
        )

    async def process_support_request(
        self,
        conversation_id: str,
        staff_id: str,
        query: str,
        request_id: str
    ) -> dict:
        """
        Process a support request through the AI agent.

        Args:
            conversation_id: Conversation ID
            staff_id: Staff member making the request
            query: Support query text
            request_id: Unique request ID for tracking

        Returns:
            Dict containing the answer, citations, and tool-call diagnostics

        Raises:
            Exception: If agent invocation fails
        """

        self.database.clear_retrieval_citations(conversation_id, request_id)
        self.database.clear_agent_tool_calls(conversation_id, request_id)

        try:
            # Invoke the agent
            result = await self.agent.ainvoke(
                {
                    "messages": [{
                        "role": "user",
                        "content": self._build_agent_prompt(query, staff_id)
                    }],
                    "files": self._skill_files.copy(),
                    "pinned_skills": [SUPPORT_SKILL_NAME],
                },
                config=self._create_trace_config(
                    conversation_id,
                    "support_orchestrator",
                    support_request_id=request_id,
                ),
            )
        except Exception:
            # Clean up on failure
            self.database.clear_retrieval_citations(conversation_id, request_id)
            self.database.clear_agent_tool_calls(conversation_id, request_id)
            raise

        # Collect citations and tool call statistics
        citations = self.database.consume_retrieval_citations(conversation_id, request_id)
        tool_call_stats = self.database.consume_agent_tool_call_stats(conversation_id, request_id)

        messages = result.get("messages", [])
        answer = extract_message_text(messages[-1]) if messages else ""

        if not answer:
            answer = "I couldn't prepare a response. Please retry or escalate this case."

        # Save the assistant's response
        self.database.save_message(
            conversation_id, "assistant", answer, citations
        )

        return {
            "conversation_id": conversation_id,
            "answer": answer,
            "citations": citations,
            "diagnostics": {"tool_calls": tool_call_stats},
        }

