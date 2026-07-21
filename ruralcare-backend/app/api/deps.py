"""
Shared FastAPI dependencies used across route modules:
- DB session per-request
- current authenticated user (from JWT)
- role-based access guards
"""
from collections.abc import Generator

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import decode_token
from app.crud.crud_user import get_user
from app.db.session import SessionLocal
from app.models.user import User, UserRole
from app.utils.exceptions import InactiveUserError, InvalidTokenError, PermissionDeniedError

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_PREFIX}/auth/login")


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_current_user(db: Session = Depends(get_db), token: str = Depends(oauth2_scheme)) -> User:
    payload = decode_token(token)
    if payload is None or payload.get("type") != "access":
        raise InvalidTokenError()

    user_id = payload.get("sub")
    if user_id is None:
        raise InvalidTokenError()

    user = get_user(db, int(user_id))
    if user is None:
        raise InvalidTokenError("User no longer exists.")
    if not user.is_active:
        raise InactiveUserError()

    return user


def get_current_active_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != UserRole.ADMIN:
        raise PermissionDeniedError("This action requires admin privileges.")
    return current_user


def require_roles(*roles: UserRole):
    """Factory dependency: use as `Depends(require_roles(UserRole.ADMIN, UserRole.CLINICIAN))`."""

    def checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in roles:
            raise PermissionDeniedError(f"Requires one of roles: {[r.value for r in roles]}")
        return current_user

    return checker
