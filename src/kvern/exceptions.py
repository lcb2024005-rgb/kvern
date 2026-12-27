class KvernError(Exception):
    """Base class for every error Kvern raises on purpose."""


class DeviceUnavailableError(KvernError):
    """The configured device does not exist on this machine."""


class InvalidRequestError(KvernError):
    """The request can never run, for example because it exceeds the context length."""
