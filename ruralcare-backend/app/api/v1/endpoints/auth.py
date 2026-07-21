from fastapi import APIRouter, Depends
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.logging_config import get_logger
from app.core.security import create_access_token, create_refresh_token, decode_token
from app.crud.crud_user import authenticate_user, create_user, get_user, get_user_by_email
from app.models.user import User
from app.schemas.token import RefreshRequest, Token
from app.schemas.user import UserCreate, UserOut
from app.utils.exceptions import AlreadyExistsError, InactiveUserError, InvalidCredentialsError, InvalidTokenError

router = APIRouter(prefix="/auth", tags=["Authentication"])
logger = get_logger(__name__)


@router.post("/register", response_model=UserOut, status_code=201)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    """Register a new health worker / clinician / admin account."""
    existing = get_user_by_email(db, user_in.email)
    if existing:
        raise AlreadyExistsError("An account with this email already exists.")

    user = create_user(db, user_in)
    logger.info("New user registered: %s (role=%s)", user.email, user.role)
    return user


@router.post("/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """OAuth2-compatible login. Use `username` field for the email address."""
    user = authenticate_user(db, form_data.username, form_data.password)
    if not user:
        logger.warning("Failed login attempt for %s", form_data.username)
        raise InvalidCredentialsError()
    if not user.is_active:
        raise InactiveUserError()

    logger.info("User logged in: %s", user.email)
    return Token(
        access_token=create_access_token(str(user.id)),
        refresh_token=create_refresh_token(str(user.id)),
    )


@router.post("/refresh", response_model=Token)
def refresh_token(payload: RefreshRequest, db: Session = Depends(get_db)):
    """Exchange a valid refresh token for a new access + refresh token pair."""
    decoded = decode_token(payload.refresh_token)
    if decoded is None or decoded.get("type") != "refresh":
        raise InvalidTokenError("Invalid or expired refresh token.")

    user = get_user(db, int(decoded["sub"]))
    if user is None or not user.is_active:
        raise InvalidTokenError("User no longer exists or is inactive.")

    return Token(
        access_token=create_access_token(str(user.id)),
        refresh_token=create_refresh_token(str(user.id)),
    )


@router.get("/me", response_model=UserOut)
def read_current_user(current_user: User = Depends(get_current_user)):
    return current_user
