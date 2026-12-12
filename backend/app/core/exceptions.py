"""Domain exception hierarchy mapped to HTTP status codes."""


class DocMindError(Exception):
    """Base error for DocMind AI domain failures."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code


class NotFoundError(DocMindError):
    status_code = 404
    error_code = "not_found"


class ConflictError(DocMindError):
    status_code = 409
    error_code = "conflict"


class ValidationError(DocMindError):
    status_code = 422
    error_code = "validation_error"


class AuthorizationError(DocMindError):
    status_code = 403
    error_code = "forbidden"


class AuthenticationError(DocMindError):
    status_code = 401
    error_code = "unauthorized"


class ProviderError(DocMindError):
    status_code = 502
    error_code = "provider_error"
