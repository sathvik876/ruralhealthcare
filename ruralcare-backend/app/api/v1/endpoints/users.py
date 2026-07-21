from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_active_admin, get_current_user, get_db
from app.core.config import settings
from app.crud.crud_user import get_user, list_users, update_user
from app.models.user import User
from app.schemas.user import UserOut, UserUpdate
from app.utils.exceptions import NotFoundError

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("", response_model=list[UserOut])
def get_users(
    skip: int = Query(0, ge=0),
    limit: int = Query(settings.DEFAULT_PAGE_SIZE, ge=1, le=settings.MAX_PAGE_SIZE),
    db: Session = Depends(get_db),
    _admin: User = Depends(get_current_active_admin),
):
    """List all users. Admin only."""
    return list_users(db, skip=skip, limit=limit)


@router.get("/{user_id}", response_model=UserOut)
def get_user_by_id(user_id: int, db: Session = Depends(get_db), _admin: User = Depends(get_current_active_admin)):
    user = get_user(db, user_id)
    if not user:
        raise NotFoundError("User not found.")
    return user


@router.patch("/{user_id}", response_model=UserOut)
def patch_user(
    user_id: int,
    user_in: UserUpdate,
    db: Session = Depends(get_db),
    _admin: User = Depends(get_current_active_admin),
):
    """Update a user's role, village, name, or active status. Admin only."""
    user = get_user(db, user_id)
    if not user:
        raise NotFoundError("User not found.")
    return update_user(db, user, user_in)


@router.get("/me/profile", response_model=UserOut)
def get_my_profile(current_user: User = Depends(get_current_user)):
    return current_user
