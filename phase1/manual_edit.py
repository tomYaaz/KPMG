"""Remember the model JSON and the last JSON a person saved. The model copy is never replaced."""

from __future__ import annotations

import copy


def begin_edit(model_json: dict, published_json: dict) -> dict:
    return {
        "model_json": copy.deepcopy(model_json),
        "published_json": copy.deepcopy(published_json),
        "last_saved": None,
    }


def save_edit(record: dict, edited_json: dict) -> dict:
    record["last_saved"] = edited_json
    return record
