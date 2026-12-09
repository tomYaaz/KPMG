"""One Pydantic check per profile field. A value is stored only after this check passes."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


def _as_text(value) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value)
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


class _Value(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str


class FirstName(_Value):
    @field_validator("value")
    @classmethod
    def present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("firstName")
        return value.strip()


class LastName(_Value):
    @field_validator("value")
    @classmethod
    def present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("lastName")
        return value.strip()


class IdentityNumber(_Value):
    @field_validator("value")
    @classmethod
    def checksum(cls, value: str) -> str:
        from phase2.profile import digits_only, israeli_id_ok

        digits = digits_only(value)
        if not digits:
            raise ValueError("idNumber")
        if len(digits) != 9:
            raise ValueError("idNumber: must be 9 digits")
        if not israeli_id_ok(digits):
            raise ValueError("idNumber: invalid checksum")
        return digits


class GenderValue(_Value):
    @field_validator("value")
    @classmethod
    def known(cls, value: str) -> str:
        from phase2.profile import GENDER_ALIASES

        if not value:
            raise ValueError("gender")
        found = GENDER_ALIASES.get(value.casefold()) or GENDER_ALIASES.get(value, "")
        if not found:
            raise ValueError("gender")
        return found


class AgeValue(_Value):
    @field_validator("value")
    @classmethod
    def bounds(cls, value: str) -> str:
        if value == "" or re.search(r"\d+\.\d+", value):
            raise ValueError("age")
        try:
            number = float(value)
        except ValueError:
            raise ValueError("age")
        if isinstance(number, float) and not number.is_integer():
            raise ValueError("age")
        age = int(number)
        if not 0 <= age <= 120:
            raise ValueError("age")
        return str(age)


class FundValue(_Value):
    @field_validator("value")
    @classmethod
    def known(cls, value: str) -> str:
        from phase2.profile import FUND_ALIASES

        if not value:
            raise ValueError("hmo")
        found = FUND_ALIASES.get(value.casefold()) or FUND_ALIASES.get(value, "")
        if not found:
            raise ValueError("hmo")
        return found


class CardNumber(_Value):
    @field_validator("value")
    @classmethod
    def nine_digits(cls, value: str) -> str:
        from phase2.profile import digits_only

        digits = digits_only(value)
        if len(digits) != 9:
            raise ValueError("cardNumber")
        return digits


class TierValue(_Value):
    @field_validator("value")
    @classmethod
    def known(cls, value: str) -> str:
        from phase2.profile import TIER_ALIASES

        if not value:
            raise ValueError("tier")
        found = TIER_ALIASES.get(value.casefold()) or TIER_ALIASES.get(value, "")
        if not found:
            raise ValueError("tier")
        return found


_MODELS = {
    "firstName": FirstName,
    "lastName": LastName,
    "idNumber": IdentityNumber,
    "gender": GenderValue,
    "age": AgeValue,
    "hmo": FundValue,
    "cardNumber": CardNumber,
    "tier": TierValue,
}


def _reason(exc: ValidationError) -> str:
    err = exc.errors()[0]
    reason = (err.get("ctx") or {}).get("error")
    if reason is not None:
        return str(reason)
    return str(err.get("msg") or "")


def _kept(field: str, raw) -> str:
    """The stored text when the check fails. Invalid identity, gender, fund, and tier are cleared."""
    from phase2.profile import _age, digits_only

    if field == "age":
        text, _ok = _age(raw)
        return text
    if field == "cardNumber":
        return digits_only(raw)
    if field in {"firstName", "lastName"}:
        return _as_text(raw).strip()
    return ""


def parse_field(field: str, raw) -> tuple[str, str]:
    """Return the stored value and an error token. An empty error means the value is valid."""
    model = _MODELS[field]
    try:
        return model(value=_as_text(raw)).value, ""
    except ValidationError as exc:
        return _kept(field, raw), _reason(exc)
