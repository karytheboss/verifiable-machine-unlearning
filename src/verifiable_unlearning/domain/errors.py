"""Domain-specific failures."""


class DomainError(ValueError):
    """Base class for violations of a project invariant."""


class InvalidTransitionError(DomainError):
    """Raised when a workflow transition is attempted out of order."""


class ReviewRequiredError(DomainError):
    """Raised when promotion is attempted without human approval."""

