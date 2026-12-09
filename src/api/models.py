"""
API request and response models.

Pydantic models for validating API inputs and outputs.
"""
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


# Conversation models
class CreateConversationResponse(BaseModel):
    """Response when creating a new conversation."""
    conversation_id: UUID
    title: str


class ConversationSummary(BaseModel):
    """Summary information for a conversation in list views."""
    id: UUID
    title: str
    created_at: str
    updated_at: str
    preview: str | None = None
    message_count: int


class ConversationListResponse(BaseModel):
    """Response containing multiple conversation summaries."""
    conversations: list[ConversationSummary]


# Message models
class MessageRequest(BaseModel):
    """Request to send a new message in a conversation."""
    message: str = Field(min_length=1, max_length=8000, description="Message content")
    message_id: UUID = Field(default_factory=uuid4, description="Unique message identifier")


class Citation(BaseModel):
    """Source citation for grounding AI responses."""
    doc_id: str = Field(description="Document identifier")
    source_type: Literal["manual", "ticket"] = Field(description="Type of source")
    source: str = Field(default="", description="Source file or location")
    score: float = Field(description="Relevance score")
    page_number: int | str | None = Field(default=None, description="Page number if applicable")
    heading_path: str | None = Field(default=None, description="Document section path")
    ticket_id: str | None = Field(default=None, description="Ticket ID if source is a ticket")
    status: str | None = Field(default=None, description="Ticket status if applicable")
    priority: str | None = Field(default=None, description="Ticket priority if applicable")
    snippet: str = Field(description="Text excerpt from source")


class MessageResult(BaseModel):
    """Result of processing a support message."""
    conversation_id: UUID
    answer: str = Field(description="AI-generated answer")
    citations: list[Citation] = Field(default_factory=list, description="Supporting evidence")


# Preference models
class PreferenceRequest(BaseModel):
    """Request to update staff preferences."""
    response_style: Literal["clear and concise", "step by step", "more technical"] = Field(
        description="Preferred response style"
    )


# Health check models
class HealthResponse(BaseModel):
    """Health check response."""
    status: Literal["ok", "not_ready"] = Field(description="Service status")
    service: str = Field(description="Service name")
    vectors_loaded: int = Field(default=0, description="Number of indexed documents")
    detail: str | None = Field(default=None, description="Additional status details")
