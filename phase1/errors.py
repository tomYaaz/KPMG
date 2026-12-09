class ExtractionError(Exception):
    def __init__(self, code: str, message: str, details: str = ""):
        self.code = code
        self.details = details
        super().__init__(message)


class UnsupportedFile(ExtractionError):
    pass


class MissingCredentials(ExtractionError):
    def __init__(self):
        super().__init__(
            "missing_credentials",
            "Export the Azure variables in the terminal that starts this app.",
        )


class UpstreamFailure(ExtractionError):
    pass
