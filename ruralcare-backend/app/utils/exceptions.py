"""
Custom, semantically-named exceptions so route code reads clearly and
error handling is centralized in app.utils.error_handlers.
"""


class AppError(Exception):
    """Base class for all application-level errors."""

    status_code = 400
    detail = "An application error occurred."

    def __init__(self, detail: str | None = None):
        self.detail = detail or self.detail
        super().__init__(self.detail)


class NotFoundError(AppError):
    status_code = 404
    detail = "Resource not found."


class AlreadyExistsError(AppError):
    status_code = 409
    detail = "Resource already exists."


class InvalidCredentialsError(AppError):
    status_code = 401
    detail = "Incorrect email or password."


class InactiveUserError(AppError):
    status_code = 403
    detail = "This user account is inactive."


class PermissionDeniedError(AppError):
    status_code = 403
    detail = "You do not have permission to perform this action."


class InvalidTokenError(AppError):
    status_code = 401
    detail = "Could not validate credentials."
