"""Azure credentials from the shell that started this process.

Nothing in this module reads a file. Export the variables in the terminal,
activate the virtualenv, then start Streamlit or the live test from that
same terminal. A .env file or a JSON file on disk is ignored. The key strings
are used only to construct Azure clients. They are not accepted by the prompt
builder, and the statistics writer has no field for them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AzureCredentials:
    document_intelligence_endpoint: str = ""
    document_intelligence_key: str = ""
    openai_endpoint: str = ""
    openai_key: str = ""
    openai_api_version: str = "2024-10-21"
    gpt_deployment: str = ""

    def missing(self) -> list[str]:
        required = {
            "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT": self.document_intelligence_endpoint,
            "AZURE_DOCUMENT_INTELLIGENCE_KEY": self.document_intelligence_key,
            "AZURE_OPENAI_ENDPOINT": self.openai_endpoint,
            "AZURE_OPENAI_API_KEY": self.openai_key,
            "AZURE_OPENAI_GPT_DEPLOYMENT": self.gpt_deployment,
        }
        return [name for name, value in required.items() if not value.strip()]

    def redacted(self) -> dict[str, str]:
        return {
            "document_intelligence_endpoint": "set" if self.document_intelligence_endpoint else "missing",
            "document_intelligence_key": "set" if self.document_intelligence_key else "missing",
            "openai_endpoint": "set" if self.openai_endpoint else "missing",
            "openai_key": "set" if self.openai_key else "missing",
            "gpt_deployment": self.gpt_deployment or "missing",
        }


def from_env() -> AzureCredentials:
    """Read the process environment. Does not open .env or any JSON file."""
    return AzureCredentials(
        document_intelligence_endpoint=os.environ.get("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", ""),
        document_intelligence_key=os.environ.get("AZURE_DOCUMENT_INTELLIGENCE_KEY", ""),
        openai_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
        openai_key=os.environ.get("AZURE_OPENAI_API_KEY", ""),
        openai_api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        gpt_deployment=os.environ.get("AZURE_OPENAI_GPT_DEPLOYMENT", ""),
    )
