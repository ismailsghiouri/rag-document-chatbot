"""Conversations: create, list, read with their messages, delete.

Questions are asked through `POST /chat` with a `conversation_id`.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.chat import CONVERSATION_NOT_FOUND_MESSAGE, SourceResponse
from app.conversations.service import (
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
)
from app.db.models import Conversation, Message, MessageRole
from app.db.session import get_session

router = APIRouter(prefix="/conversations", tags=["conversations"])

SessionDep = Annotated[Session, Depends(get_session)]


class ConversationResponse(BaseModel):
    id: uuid.UUID
    # Null until the first question is answered.
    title: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(cls, conversation: Conversation) -> "ConversationResponse":
        return cls(
            id=conversation.id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )


class MessageResponse(BaseModel):
    id: int
    role: MessageRole
    content: str
    # User messages: the standalone question searched. Null for assistant messages.
    search_query: str | None
    # Assistant messages: the sources, as in the `sources` event of /chat. Null for user ones.
    sources: list[SourceResponse] | None
    created_at: datetime

    @classmethod
    def from_model(cls, message: Message) -> "MessageResponse":
        return cls(
            id=message.id,
            role=message.role,
            content=message.content,
            search_query=message.search_query,
            sources=(
                None
                if message.sources is None
                else [SourceResponse.model_validate(source) for source in message.sources]
            ),
            created_at=message.created_at,
        )


class ConversationDetailResponse(ConversationResponse):
    # Oldest first.
    messages: list[MessageResponse]


@router.post("", status_code=status.HTTP_201_CREATED)
def new_conversation(session: SessionDep) -> ConversationResponse:
    return ConversationResponse.from_model(create_conversation(session))


@router.get("")
def get_conversations(session: SessionDep) -> list[ConversationResponse]:
    """Most recently active first."""
    return [ConversationResponse.from_model(c) for c in list_conversations(session)]


@router.get("/{conversation_id}")
def get_conversation_by_id(
    conversation_id: uuid.UUID, session: SessionDep
) -> ConversationDetailResponse:
    conversation = get_conversation(session, conversation_id)
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONVERSATION_NOT_FOUND_MESSAGE)
    return ConversationDetailResponse(
        **ConversationResponse.from_model(conversation).model_dump(),
        messages=[MessageResponse.from_model(m) for m in conversation.messages],
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_conversation(conversation_id: uuid.UUID, session: SessionDep) -> Response:
    if not delete_conversation(session, conversation_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONVERSATION_NOT_FOUND_MESSAGE)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
