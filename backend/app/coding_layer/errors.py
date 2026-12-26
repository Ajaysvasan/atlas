"""Every failure the coding layer reports: a stable code, a gRPC status name and a message safe to show."""

from typing import Mapping


class CodingError(Exception):
    """Raised with text written for the end user: never an exception, a host path or a secret."""

    code = "INTERNAL"
    status = "INTERNAL"

    def __init__(self, message: str, *, code: str | None = None, status: str | None = None,
                 retry_after: int | None = None, details: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status
        self.retry_after = retry_after
        self.details = dict(details or {})


class NotFound(CodingError):
    code, status = "CODING_NOT_FOUND", "NOT_FOUND"

    def __init__(self, what: str = "resource") -> None:
        super().__init__(f"No such {what}.")


class Invalid(CodingError):
    code, status = "CODING_INVALID", "INVALID_ARGUMENT"


class Conflict(CodingError):
    code, status = "CODING_CONFLICT", "ABORTED"


class Stale(CodingError):
    code, status = "CODING_STALE", "FAILED_PRECONDITION"


class Busy(CodingError):
    code, status = "CODING_BUSY", "RESOURCE_EXHAUSTED"

    def __init__(self, message: str = "Coding is busy; try again shortly.", retry_after: int = 10) -> None:
        super().__init__(message, retry_after=retry_after)


class SetupRequired(CodingError):
    code, status = "CODING_SETUP_REQUIRED", "FAILED_PRECONDITION"


class ConsentRequired(CodingError):
    code, status = "CONSENT_REQUIRED", "FAILED_PRECONDITION"


class RootUnavailable(CodingError):
    code, status = "ROOT_UNAVAILABLE", "FAILED_PRECONDITION"


class StorageFull(CodingError):
    code, status = "INSUFFICIENT_STORAGE", "RESOURCE_EXHAUSTED"


class PayloadTooLarge(CodingError):
    code, status = "PAYLOAD_TOO_LARGE", "RESOURCE_EXHAUSTED"


class ContextTooLarge(CodingError):
    code, status = "CONTEXT_TOO_LARGE", "FAILED_PRECONDITION"


class ModelUnavailable(CodingError):
    code, status = "MODEL_UNAVAILABLE", "UNAVAILABLE"


# Provider failure category -> (code, status, message). The categories come from the adapters.
PROVIDER_FAILURES = {
    "auth": ("PROVIDER_AUTH", "FAILED_PRECONDITION",
             "The provider rejected the API key. Replace it in Coding settings."),
    "entitlement": ("PROVIDER_ENTITLEMENT", "FAILED_PRECONDITION",
                    "The provider account cannot use this model (billing, credits or access)."),
    "rate_limit": ("PROVIDER_RATE_LIMIT", "RESOURCE_EXHAUSTED",
                   "The provider is rate limiting this key; try again shortly."),
    "overloaded": ("PROVIDER_OVERLOADED", "UNAVAILABLE",
                   "The provider is overloaded right now; try again in a minute or choose another model."),
    "timeout": ("PROVIDER_TIMEOUT", "DEADLINE_EXCEEDED", "The provider did not answer in time."),
    "network": ("PROVIDER_NETWORK", "UNAVAILABLE", "The provider could not be reached from this machine."),
    "model": ("PROVIDER_MODEL", "FAILED_PRECONDITION",
              "The provider does not offer this model to this key, or it does not support this use. "
              "Choose another model in Coding settings."),
    "context": ("CONTEXT_TOO_LARGE", "FAILED_PRECONDITION",
                "The request was larger than the model accepts."),
    "provider": ("PROVIDER_ERROR", "UNAVAILABLE", "The provider failed to answer."),
}


class ProviderFailure(CodingError):
    def __init__(self, category: str, retry_after: int | None = None) -> None:
        code, status, message = PROVIDER_FAILURES.get(category, PROVIDER_FAILURES["provider"])
        super().__init__(message, code=code, status=status, retry_after=retry_after)
        self.category = category if category in PROVIDER_FAILURES else "provider"


class Cancelled(Exception):
    """The run was cancelled, or lost its credential or consent; not an error to report as a failure."""

    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(reason)
        self.reason = reason
