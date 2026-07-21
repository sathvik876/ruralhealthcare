"""
Database initialization.

Creates all tables (SQLite, so no migration framework is required for this
project) and seeds a first admin user if the users table is empty, so the
API is usable immediately after a fresh clone.
"""
from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.security import hash_password
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.models.user import User, UserRole

logger = get_logger(__name__)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables ensured (create_all complete).")

    db = SessionLocal()
    try:
        _seed_first_admin(db)
    finally:
        db.close()


def _seed_first_admin(db) -> None:
    existing_user_count = db.query(User).count()
    if existing_user_count > 0:
        return

    admin = User(
        full_name=settings.FIRST_ADMIN_NAME,
        email=settings.FIRST_ADMIN_EMAIL,
        hashed_password=hash_password(settings.FIRST_ADMIN_PASSWORD),
        role=UserRole.ADMIN,
        village=None,
        is_active=True,
    )
    db.add(admin)
    db.commit()
    logger.info("Seeded first admin user: %s", settings.FIRST_ADMIN_EMAIL)
