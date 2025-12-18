"""Domain errors. The API layer maps these to HTTP responses in one place."""


class VMEError(Exception):
    """Base class for expected, user-presentable failures."""


class NotFoundError(VMEError):
    pass


class InvalidMediaError(VMEError):
    """The file is unsupported, corrupt, or not what its extension claims."""


class PathNotAllowedError(VMEError):
    """A requested path is outside the configured import roots."""


class ConflictError(VMEError):
    """The operation clashes with current state, e.g. a scan is already running."""


class ModelsUnavailableError(VMEError):
    """Model weights are missing or the inference process could not start."""


class InferenceError(VMEError):
    """A model call failed for reasons specific to its input or the runtime."""


class IndexCorruptError(VMEError):
    """An on-disk vector index is unreadable or inconsistent with its manifest."""
