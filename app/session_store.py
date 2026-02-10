import os
import uuid
import logging
from typing import Optional, List

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.models import Base, ChatSession, ChatMessage

logger = logging.getLogger(__name__)


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./chat.db"
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base.metadata.create_all(bind=engine)


def _get_db() -> Session:
    return SessionLocal()


# --------------------------------------------------
# Create Session Per User
# --------------------------------------------------
def create_session(user_id: str, tenant_id: str) -> str:

    db: Optional[Session] = None

    try:
        db = _get_db()

        session = ChatSession(
            user_id=user_id,
            tenant_id=tenant_id
        )

        db.add(session)
        db.commit()
        db.refresh(session)

        return session.id

    except Exception:
        logger.exception("DB create_session failed")
        return str(uuid.uuid4())

    finally:
        if db:
            db.close()


# --------------------------------------------------
# Save Chat Message
# --------------------------------------------------
def save_message(session_id: str, role: str, content: str):

    db: Optional[Session] = None

    try:
        db = _get_db()

        msg = ChatMessage(
            session_id=session_id,
            role=role,
            content=content
        )

        db.add(msg)
        db.commit()

    except Exception:
        logger.exception("DB save_message failed")

    finally:
        if db:
            db.close()


# --------------------------------------------------
# Get Session Messages (History)
# --------------------------------------------------
def get_session_messages(session_id: str) -> List[ChatMessage]:

    db: Optional[Session] = None

    try:
        db = _get_db()

        msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )

        return msgs

    except Exception:
        logger.exception("DB get_session_messages failed")
        return []

    finally:
        if db:
            db.close()
