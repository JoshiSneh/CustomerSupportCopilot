"""
API endpoints for the Customer Support Copilot.

This module defines all REST API endpoints for:
- Conversation management
- Message sending with streaming responses
- Staff preferences
- Health checks
"""
import json
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse

from src.core.config import settings
from src.api.models import (
    ConversationListResponse,
    CreateConversationResponse,
    HealthResponse,
    MessageRequest,
    MessageResult,
    PreferenceRequest,
)

logger = logging.getLogger(__name__)

# Create API router with version prefix
router = APIRouter(prefix=settings.api_prefix)


def get_app_container(request: Request):
    """
    Get the application service container from request state.

    Args:
        request: FastAPI request object

    Returns:
        Service container with database, vector_store, and copilot

    Raises:
        HTTPException: If services are not initialized
    """
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=503,
            detail="Application services are not ready."
        )
    return container


def verify_conversation_access(container, conversation_id: str) -> None:
    """
    Verify that the current staff member has access to a conversation.

    Args:
        container: Application service container
        conversation_id: Conversation ID to check

    Raises:
        HTTPException: If conversation not found or access denied
    """
    if not container.database.verify_conversation_ownership(
        conversation_id,
        settings.local_staff_id
    ):
        raise HTTPException(status_code=404, detail="Conversation not found.")


def format_sse_event(event_type: str, payload: dict) -> str:
    """
    Format a Server-Sent Events (SSE) message.

    Args:
        event_type: Event type name
        payload: Event data

    Returns:
        Formatted SSE string
    """
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


# Conversation endpoints

@router.post("/conversations", response_model=CreateConversationResponse)
def create_new_conversation(request: Request):
    """
    Create a new conversation.

    Returns:
        New conversation ID and title
    """
    container = get_app_container(request)
    conversation = container.database.create_conversation(settings.local_staff_id)
    return {
        "conversation_id": conversation["id"],
        "title": conversation["title"]
    }


@router.get("/conversations", response_model=ConversationListResponse)
def list_recent_conversations(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100, description="Maximum number of conversations to return")
):
    """
    List recent conversations for the current user.

    Args:
        limit: Maximum number of conversations to return (1-100)

    Returns:
        List of conversation summaries
    """
    container = get_app_container(request)
    conversations = container.database.list_conversations(
        settings.local_staff_id,
        limit=limit
    )
    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}")
def get_conversation_details(conversation_id: UUID, request: Request):
    """
    Get a single conversation with all messages.

    Args:
        conversation_id: Conversation UUID

    Returns:
        Conversation details including all messages

    Raises:
        HTTPException: If conversation not found
    """
    container = get_app_container(request)
    verify_conversation_access(container, str(conversation_id))

    conversation = container.database.get_conversation(
        str(conversation_id),
        settings.local_staff_id
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    return conversation


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_existing_conversation(conversation_id: UUID, request: Request):
    """
    Delete a conversation and all associated data.

    This removes:
    - Conversation and messages
    - Agent checkpoints
    - Citations and tool call records

    Args:
        conversation_id: Conversation UUID

    Raises:
        HTTPException: If conversation not found or deletion fails
    """
    container = get_app_container(request)
    conversation_id_str = str(conversation_id)

    if not container.database.verify_conversation_ownership(
        conversation_id_str,
        settings.local_staff_id
    ):
        raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        # Clear agent memory first (LangGraph checkpoints)
        container.checkpointer.delete_thread(conversation_id_str)

        # Delete from database
        deleted = container.database.delete_conversation(
            conversation_id_str,
            settings.local_staff_id
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Conversation deletion failed for %s", conversation_id_str)
        raise HTTPException(
            status_code=503,
            detail="Could not delete this conversation."
        ) from exc

    return Response(status_code=204)


# Message endpoints

@router.post(
    "/conversations/{conversation_id}/messages:stream",
    responses={200: {"content": {"text/event-stream": {}}}}
)
async def send_message_streaming(
    conversation_id: UUID,
    body: MessageRequest,
    request: Request
):
    """
    Send a message and stream the AI response.

    This endpoint uses Server-Sent Events to stream:
    - Status updates during processing
    - Final answer with citations
    - Errors if processing fails

    Args:
        conversation_id: Conversation UUID
        body: Message request with content

    Returns:
        StreamingResponse with SSE events
    """
    container = get_app_container(request)
    conversation_id_str = str(conversation_id)
    verify_conversation_access(container, conversation_id_str)

    # Save user message
    container.database.save_message(
        conversation_id_str,
        "user",
        body.message,
        status="received"
    )

    async def generate_events():
        """Generate SSE events for the response stream."""
        yield format_sse_event(
            "status",
            {"message": "..."}
        )

        try:

            result = await container.support_service.process_support_request(
                conversation_id_str,
                settings.local_staff_id,
                body.message,
                str(body.message_id)
            )

            # Validate and send final result
            payload = MessageResult.model_validate(result).model_dump(mode="json")
            yield format_sse_event("completed", payload)

        except Exception:
            logger.exception("Support request failed for conversation %s", conversation_id_str)
            yield format_sse_event(
                "error",
                {"message": "The support run failed. Check backend logs and retry."}
            )

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# Preference endpoints

@router.get("/preferences")
def get_staff_preferences(request: Request):
    """
    Get the current staff member's response style preference.

    Returns:
        Current response style setting
    """
    container = get_app_container(request)
    response_style = container.database.get_staff_preference(settings.local_staff_id)
    return {"response_style": response_style}


@router.put("/preferences")
def update_staff_preferences(body: PreferenceRequest, request: Request):
    """
    Update the staff member's response style preference.

    Args:
        body: New preference settings

    Returns:
        Updated response style
    """
    container = get_app_container(request)
    container.database.set_staff_preference(
        settings.local_staff_id,
        body.response_style
    )
    return {"response_style": body.response_style}


# Health check endpoints

def register_health_endpoints(app):
    """
    Register health check endpoints on the main FastAPI app.

    Args:
        app: FastAPI application instance
    """

    @app.get("/health/live", response_model=HealthResponse)
    def health_liveness_check():
        """
        Liveness probe - is the service running?

        Returns:
            Basic health status
        """
        return HealthResponse(
            status="ok",
            service="customer-support-copilot"
        )

    @app.get("/health/ready", response_model=HealthResponse)
    def health_readiness_check(request: Request):
        """
        Readiness probe - is the service ready to handle requests?

        Checks:
        - Services initialized
        - Vector store loaded

        Returns:
            Detailed health status
        """
        container = getattr(request.app.state, "container", None)

        if container is None:
            startup_error = getattr(
                request.app.state,
                "startup_error",
                "Services are not initialized."
            )
            return HealthResponse(
                status="not_ready",
                service="customer-support-copilot",
                detail=startup_error
            )

        return HealthResponse(
            status="ok",
            service="customer-support-copilot",
            vectors_loaded=container.vector_store.count
        )
