class UserFacingError(RuntimeError):
    """An error whose message is written for end users and is safe to return.

    Any other exception may carry internal details (paths, provider responses,
    SQL) and must be logged rather than sent to the client.
    """
