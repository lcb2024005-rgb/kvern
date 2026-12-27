def clear_tracebacks(error: BaseException) -> None:
    """Forget where an error and its causes came from.

    Tracebacks keep every local variable of the failed calls alive, including large tensors,
    for as long as someone holds on to the error.
    """
    cleared = []
    cause: BaseException | None = error
    while cause is not None and cause not in cleared:
        cause.__traceback__ = None
        cleared.append(cause)
        cause = cause.__cause__ or cause.__context__


class KvernError(Exception):
    """Base class for every error Kvern raises on purpose."""


class DeviceUnavailableError(KvernError):
    """The configured device does not exist on this machine."""


class ModelLoadError(KvernError):
    """The model files are missing, damaged or of a kind Kvern does not support."""


class NumericalError(KvernError):
    """The model produced NaN or infinite scores, so no token can be chosen."""


class InvalidRequestError(KvernError):
    """The request can never run, for example because it exceeds the context length."""


class QueueFullError(KvernError):
    """Too many requests are waiting. The same request may succeed later."""


class QueueTimeoutError(KvernError):
    """The request waited too long to be started. It may succeed later."""


class RequestTimeoutError(KvernError):
    """The request took longer than a request may take."""
