import asyncio
import json
import os
import re
import time
from pathlib import Path

from phase2.catalog import load_catalog
from phase2.figures import figures_supported
from phase2.handler import MINI_DEPLOYMENT, GPT_DEPLOYMENT, UpstreamError, handle_chat
from phase2.ops_log import record, snapshot
from phase2.profile import confirmation_message, confirmation_rows, normalize_profile, retain_profile, speak_english, with_english_names
from phase2.prompts import COLLECTION_PROMPT, INVITE, NO_FIGURE, QA_PROMPT, TRANSLATE_PROMPT, qa_messages

CATALOG = load_catalog()
SECRET = "super-secret-oa-key"
CLALIT_VISION = "חינם כל חצי שנה, כולל בדיקת שדה ראייה"
MACABI_VISION = "כולל בדיקת לחץ תוך עיני"
MEUHEDET_VISION = "כולל מיפוי רשתית"


class Chat:
    def __init__(self, qa=None, collect=None, delay: float = 0):
        self.qa = qa if qa is not None else {
            "answer": "Listed in the citation.",
            "citations": [],
            "supported": True,
            "membershipChangeRequested": False,
        }
        self.collect = collect if collect is not None else {
            "assistantMessage": "Review the profile.",
            "profile": {},
            "missing": [],
            "confirmed": False,
        }
        self.delay = delay
        self.calls = []
        self.active = 0
        self.peak = 0

    async def complete(self, messages, deployment):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.calls.append((deployment, messages))
        if self.delay:
            await asyncio.sleep(self.delay)
        self.active -= 1
        blob = "\n".join(str(item.get("content") or "") for item in messages if isinstance(item, dict))
        if "Translate it into English." in blob:
            source = str(messages[-1].get("content") or "").split("\n\n", 1)[-1]
            text = source.replace("חינם", "free")
            text = re.sub(r"[\u0590-\u05FF]+", "benefit", text)
            return {"translation": text}
        if "Translate these Hebrew phrases into English." in blob:
            raw = str(messages[-1].get("content") or "").split("\n", 1)[-1]
            phrases = json.loads(raw)
            return {"translations": {phrase: re.sub(r"[\u0590-\u05FF]+", "benefit", phrase) for phrase in phrases}}
        if deployment == GPT_DEPLOYMENT:
            return self.qa
        return self.collect


class Embedder:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.fail:
            raise TimeoutError("ada")
        vector = [0.0, 0.0]
        folded = text.casefold()
        if "ראייה" in text or "vision" in folded:
            vector[0] = 1.0
        elif "שיניים" in text or "dental" in folded:
            vector[1] = 1.0
        else:
            vector[0] = 0.2
        return vector


def member(**overrides) -> dict:
    profile = {
        "firstName": "Yael",
        "lastName": "Levi",
        "idNumber": "123456782",
        "gender": "נקבה",
        "age": "40",
        "hmo": "כללית",
        "cardNumber": "111111111",
        "tier": "זהב",
    }
    profile.update(overrides)
    return profile


def _texts(result) -> str:
    return "\n".join(passage["text"] for passage in result.passages)


def test_the_parser_splits_each_fund_cell_into_three_tiers():
    benefits = CATALOG.benefits
    assert len(benefits) == 324
    assert all(record.text for record in benefits)
    assert {record.fund for record in benefits} == {"מכבי", "מאוחדת", "כללית"}
    assert {record.tier for record in benefits} == {"זהב", "כסף", "ארד"}
    for domain in {record.domain for record in benefits}:
        rows = [record for record in benefits if record.domain == domain]
        assert {record.fund for record in rows} == {"מכבי", "מאוחדת", "כללית"}
        assert {record.tier for record in rows} == {"זהב", "כסף", "ארד"}
    vision = [
        record.text
        for record in benefits
        if record.service == "בדיקות ראייה" and record.fund == "כללית" and record.tier == "זהב"
    ]
    assert vision == [CLALIT_VISION]


def test_an_english_confirmation_shows_the_tier_in_english():
    saved = with_english_names(member())
    assert saved["hmo"] == "כללית" and saved["hmoEnglish"] == "Clalit"
    assert saved["tier"] == "זהב" and saved["tierEnglish"] == "gold"
    assert saved["gender"] == "נקבה" and saved["genderEnglish"] == "female"
    assert confirmation_rows(saved, "en") == [
        ("firstName", "Yael"),
        ("lastName", "Levi"),
        ("idNumber", "123456782"),
        ("gender", "female"),
        ("age", "40"),
        ("hmo", "Clalit"),
        ("cardNumber", "111111111"),
        ("tier", "gold"),
    ]
    assert ("hmo", "כללית") in confirmation_rows(saved, "he")
    assert ("tier", "זהב") in confirmation_rows(saved, "he")
    assert ("gender", "נקבה") in confirmation_rows(saved, "he")
    woman, errors = normalize_profile(member(gender="woman", hmo="Clalit", tier="gold"))
    assert errors == []
    paired = with_english_names(woman)
    assert paired["hmo"] == "כללית" and paired["hmoEnglish"] == "Clalit"
    assert paired["tier"] == "זהב" and paired["tierEnglish"] == "gold"
    assert paired["gender"] == "נקבה" and paired["genderEnglish"] == "female"
    for pairs in (
        (("כללית", "Clalit"), ("מכבי", "Maccabi"), ("מאוחדת", "Meuhedet")),
        (("זהב", "gold"), ("כסף", "silver"), ("ארד", "bronze")),
        (("זכר", "male"), ("נקבה", "female"), ("אחר", "other")),
    ):
        assert len({hebrew for hebrew, _ in pairs}) == len(pairs)
        assert len({english.casefold() for _, english in pairs}) == len(pairs)
    assert speak_english("Please confirm כללית, זהב, נקבה.") == "Please confirm Clalit, gold, female."
    chat = Chat(collect={"assistantMessage": "Please confirm כללית, זהב, and נקבה.", "profile": {}, "missing": [], "confirmed": False})
    result = asyncio.run(
        handle_chat(
            {"phase": "confirm", "confirmed": True, "language": "en", "message": "is this right?", "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.assistant_message.startswith("Please confirm these details, or name a correction.")
    assert "First name: Yael" in result.assistant_message
    assert "Health fund: Clalit" in result.assistant_message
    assert "Tier: gold" in result.assistant_message
    assert "Gender: female" in result.assistant_message
    assert "Identity number: 123456782" in result.assistant_message
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    assert len(chat.calls) == 1
    hebrew = asyncio.run(
        handle_chat(
            {"phase": "confirm", "confirmed": True, "language": "he", "message": "זה נכון?", "profile": member(), "history": []},
            chat=Chat(collect={"assistantMessage": "Please confirm the details.", "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert hebrew.assistant_message.startswith("אשר את הפרטים האלה, או ציין מה לשנות.")
    assert "שם פרטי: Yael" in hebrew.assistant_message
    assert "קופת חולים: כללית" in hebrew.assistant_message
    assert "רובד: זהב" in hebrew.assistant_message
    assert "מין: נקבה" in hebrew.assistant_message
    assert "Please confirm" not in hebrew.assistant_message


def test_identity_card_age_and_gender_rules():
    valid, errors = normalize_profile(member(idNumber="123-456-782", cardNumber="111 111 111", gender="אישה", age="0"))
    assert errors == []
    assert valid["idNumber"] == "123456782"
    assert valid["cardNumber"] == "111111111"
    assert valid["gender"] == "נקבה"
    assert valid["age"] == "0"
    woman, woman_errors = normalize_profile(member(gender="woman"))
    assert woman_errors == []
    assert woman["gender"] == "נקבה"
    english, english_errors = normalize_profile(member(hmo="Clalit", tier="gold"))
    assert english_errors == []
    assert (english["hmo"], english["tier"]) == ("כללית", "זהב")
    rejected, rejected_errors = normalize_profile(member(idNumber="123456789"))
    assert rejected["idNumber"] == ""
    assert "idNumber: invalid checksum" in rejected_errors
    dashed_rejected, dashed_errors = normalize_profile(member(idNumber="123-456-789"))
    assert dashed_rejected["idNumber"] == ""
    assert "idNumber: invalid checksum" in dashed_errors
    card_profile, bad_card = normalize_profile(member(cardNumber="111111111", idNumber="111111111"))
    assert card_profile["idNumber"] == ""
    assert "idNumber: invalid checksum" in bad_card
    assert "cardNumber" not in bad_card
    assert normalize_profile(member(age="120"))[1] == []
    assert "age" in normalize_profile(member(age="-1"))[1]
    assert "age" in normalize_profile(member(age="120.5"))[1]
    assert "age" in normalize_profile(member(age="121"))[1]
    man, man_errors = normalize_profile(member(gender="גבר"))
    assert man_errors == []
    assert man["gender"] == "זכר"
    other, other_errors = normalize_profile(member(gender="אחר"))
    assert other_errors == []
    assert other["gender"] == "אחר"
    assert "gender" in normalize_profile(member(gender="כחול"))[1]


def test_a_gender_question_lists_the_three_choices_in_both_languages():
    english = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "Yael",
                "profile": member(firstName="", gender=""),
                "history": [],
            },
            chat=Chat(collect={"assistantMessage": "What is your gender?", "profile": {"firstName": "Yael"}, "missing": ["gender"]}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert english.assistant_message == "What is your gender? Choose male, female, or other."
    assert english.profile["gender"] == ""
    hebrew = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "he",
                "message": "יעל",
                "profile": member(firstName="", gender=""),
                "history": [],
            },
            chat=Chat(collect={"assistantMessage": "מה המין שלך?", "profile": {"firstName": "יעל"}, "missing": ["gender"]}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert "זכר" in hebrew.assistant_message
    assert "נקבה" in hebrew.assistant_message
    assert "אחר" in hebrew.assistant_message
    assert hebrew.profile["gender"] == ""


def test_a_gender_reply_must_be_one_of_the_three_choices():
    asked = [{"role": "assistant", "content": "What is your gender? Choose male, female, or other."}]
    rejected = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "purple",
                "profile": member(gender=""),
                "history": asked,
            },
            chat=Chat(collect={"assistantMessage": "What is your age?", "profile": {"gender": "אחר"}, "missing": []}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert rejected.profile["gender"] == ""
    assert rejected.assistant_message == "What is your gender? Choose male, female, or other."
    accepted = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "female",
                "profile": member(gender=""),
                "history": asked,
            },
            chat=Chat(collect={"assistantMessage": "What is your age?", "profile": {}, "missing": ["age"]}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert accepted.profile["gender"] == "נקבה"
    assert "Gender: female" in accepted.assistant_message
    assert accepted.assistant_message.startswith("Please confirm these details")
    hebrew_asked = [{"role": "assistant", "content": "מה המין? בחר זכר, נקבה, או אחר."}]
    hebrew_rejected = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "he",
                "message": "כחול",
                "profile": member(gender=""),
                "history": hebrew_asked,
            },
            chat=Chat(collect={"assistantMessage": "מה הגיל?", "profile": {"gender": "זכר"}, "missing": []}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert hebrew_rejected.profile["gender"] == ""
    assert hebrew_rejected.assistant_message == "מה המין? בחר זכר, נקבה, או אחר."
    hebrew_accepted = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "he",
                "message": "גבר",
                "profile": member(gender=""),
                "history": hebrew_asked,
            },
            chat=Chat(collect={"assistantMessage": "מה הגיל?", "profile": {}, "missing": ["age"]}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert hebrew_accepted.profile["gender"] == "זכר"
    assert "מין: זכר" in hebrew_accepted.assistant_message
    assert hebrew_accepted.assistant_message.startswith("אשר את הפרטים")


def test_a_new_identity_number_is_not_labeled_as_a_checksum_failure():
    chat = Chat(collect={"assistantMessage": "What is your gender?", "profile": {"idNumber": "123456782"}, "missing": ["gender"]})
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "123456782",
                "profile": member(idNumber=""),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    first = json.dumps(chat.calls[0][1], ensure_ascii=False)
    assert "invalid checksum" not in first
    assert "Validation errors" not in first
    assert result.profile["idNumber"] == "123456782"
    assert len(chat.calls) == 1
    assert "Identity number: 123456782" in result.assistant_message
    assert result.assistant_message.startswith("Please confirm these details")


def test_a_valid_identity_number_stays_saved_while_another_field_is_missing():
    chat = Chat(collect={"assistantMessage": "What is your gender?", "profile": {"idNumber": "123456782"}, "missing": ["gender"]})
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "123456782",
                "profile": member(idNumber="", gender=""),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.profile["idNumber"] == "123456782"
    assert result.assistant_message == "What is your gender? Choose male, female, or other."
    assert len(chat.calls) == 1
    assert "failed the checksum" not in json.dumps(chat.calls[0][1], ensure_ascii=False)


def test_a_checksum_failure_is_explained_by_the_model():
    chat = Chat(
        collect={
            "assistantMessage": "Please provide your identity number. The previous number failed the checksum.",
            "profile": {"idNumber": "123456789"},
            "missing": [],
        }
    )
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "123456789",
                "profile": member(idNumber=""),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.profile["idNumber"] == ""
    assert "checksum" in result.assistant_message.casefold()
    reason = json.dumps(chat.calls[-1][1], ensure_ascii=False)
    assert "idNumber: invalid checksum" in reason
    collect_source = (Path(__file__).resolve().parents[1] / "phase2" / "collect.py").read_text(encoding="utf-8")
    assert "Please provide your identity number" not in collect_source


def test_a_repeated_checksum_reply_does_not_reject_a_valid_identity_number():
    class Replies(Chat):
        def __init__(self):
            super().__init__()
            self._replies = [
                {
                    "assistantMessage": "The identity number you provided failed the checksum. Please provide your identity number again.",
                    "profile": {},
                    "missing": ["idNumber"],
                },
                {"assistantMessage": "What is your gender?", "profile": {"idNumber": "123456782"}, "missing": ["gender"]},
            ]

        async def complete(self, messages, deployment):
            self.calls.append((deployment, messages))
            return self._replies.pop(0)

    chat = Replies()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "123456782",
                "profile": member(idNumber="", gender=""),
                "history": [
                    {
                        "role": "assistant",
                        "content": "The identity number you provided failed the checksum. Please provide your identity number again.",
                    }
                ],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert "failed the checksum" not in json.dumps(chat.calls[0][1], ensure_ascii=False)
    assert result.profile["idNumber"] == "123456782"
    assert result.assistant_message == "What is your gender? Choose male, female, or other."
    assert "checksum" not in result.assistant_message.casefold()


def test_a_hebrew_yes_moves_from_confirmation_to_questions():
    shown = confirmation_message(member(), "he")
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "כן",
                "profile": member(),
                "history": [{"role": "assistant", "content": shown}],
            },
            chat=Chat(collect={"assistantMessage": "מה השאלה?", "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert "הפרטים אושרו" in result.assistant_message
    assert "קופת חולים: כללית" in result.assistant_message
    assert "מין: נקבה" in result.assistant_message


def test_a_hebrew_approval_enters_questions_without_repeating_validation():
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "אני מאשר",
                "profile": member(),
                "history": [{"role": "assistant", "content": "הפרטים אומתו. אפשר להמשיך."}],
            },
            chat=Chat(
                collect={
                    "assistantMessage": "הפרטים אומתו.",
                    "profile": {"lastName": "Cohen"},
                    "missing": [],
                    "confirmed": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert result.assistant_message.startswith("הפרטים אושרו")
    assert "קופת חולים: כללית" in result.assistant_message
    assert "שם משפחה: Levi" in result.assistant_message
    assert "Cohen" not in result.assistant_message


def test_a_bad_identity_fund_or_age_is_asked_again_in_both_languages():
    cases = (
        ("en", "123456789", "What is your identity number?", "idNumber", {"idNumber": "123456789"}, "checksum", "idNumber"),
        ("he", "123456789", "מה מספר הזהות?", "idNumber", {"idNumber": "123456789"}, "ביקורת", "idNumber"),
        ("en", "Leumit", "What is your health fund?", "hmo", {"hmo": "כללית"}, "Clalit", "hmo"),
        ("he", "לאומית", "מה קופת החולים?", "hmo", {"hmo": "לאומית"}, "כללית", "hmo"),
        ("en", "121", "What is your age?", "age", {"age": "40"}, "0 to 120", "age"),
        ("he", "לא", "מה הגיל?", "age", {"age": "40"}, "0 ל-120", "age"),
    )
    for language, message, question, field, stored, expected, error in cases:
        result = asyncio.run(
            handle_chat(
                {
                    "phase": "collect",
                    "confirmed": False,
                    "language": language,
                    "message": message,
                    "profile": member(**{field: ""}),
                    "history": [{"role": "assistant", "content": question}],
                },
                chat=Chat(collect={"assistantMessage": "What is your gender?", "profile": stored, "missing": ["gender"]}),
                embedder=Embedder(),
                catalog=CATALOG,
            )
        )
        assert result.phase == "collect", language
        assert result.confirmed is False
        assert result.profile[field] == ""
        assert expected in result.assistant_message
        assert any(error in item for item in result.missing)
        assert not result.assistant_message.startswith("Please confirm")
        assert not result.assistant_message.startswith("אשר את הפרטים")


def test_a_digit_reply_to_the_first_name_is_not_an_identity_error():
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "2",
                "profile": {},
                "history": [{"role": "assistant", "content": "Please provide your first name."}],
            },
            chat=Chat(
                collect={
                    "assistantMessage": "The identity number must be 9 digits. Enter it again.",
                    "profile": {"idNumber": "2"},
                    "missing": ["idNumber"],
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "collect"
    assert result.profile["firstName"] == ""
    assert result.profile["idNumber"] == ""
    assert result.assistant_message == "What is your first name?"
    assert "9 digits" not in result.assistant_message
    assert "identity number" not in result.assistant_message.casefold()
    saved = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "2",
                "profile": {},
                "history": [{"role": "assistant", "content": "Please provide your first name."}],
            },
            chat=Chat(collect={"assistantMessage": "What is your last name?", "field": "firstName", "value": "2", "missing": ["lastName"]}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert saved.profile["firstName"] == "2"
    assert saved.assistant_message == "What is your last name?"
    assert "identity number" not in saved.assistant_message.casefold()


def test_a_latest_value_is_stored_only_after_pydantic_accepts_it():
    saved = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "40",
                "profile": member(age="", cardNumber=""),
                "history": [{"role": "assistant", "content": "What is your age?"}],
            },
            chat=Chat(collect={"field": "age", "value": "40", "assistantMessage": "What is your HMO card number?"}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert saved.profile["age"] == "40"
    assert saved.profile["cardNumber"] == ""
    assert "card" in saved.assistant_message.casefold()
    rejected = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "121",
                "profile": member(age=""),
                "history": [{"role": "assistant", "content": "What is your age?"}],
            },
            chat=Chat(collect={"field": "age", "value": "40", "assistantMessage": "What is your HMO card number?"}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert rejected.profile["age"] == ""
    assert rejected.phase == "collect"
    assert "0 to 120" in rejected.assistant_message


def test_a_question_before_confirmation_retrieves_nothing():
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": False,
                "language": "en",
                "message": "how much is a dental cleaning?",
                "profile": member(),
                "history": [],
            },
            chat=Chat(),
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.passages == []
    assert result.pending_question == "how much is a dental cleaning?"
    assert embedder.calls == []
    assert result.profile["firstName"] == "Yael"
    assert result.profile["lastName"] == "Levi"


def test_confirmation_shows_the_validated_names_and_does_not_answer():
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {"phase": "collect", "confirmed": False, "language": "en", "message": "that is me", "profile": member(), "history": []},
            chat=Chat(),
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.profile["firstName"] == "Yael"
    assert result.profile["lastName"] == "Levi"
    assert embedder.calls == []


def test_an_incomplete_profile_is_not_answered():
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "בדיקות ראייה",
                "profile": member(lastName=""),
                "pendingQuestion": "בדיקות ראייה",
                "history": [],
            },
            chat=Chat(),
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "collect"
    assert result.confirmed is False
    assert result.pending_question == ""
    assert result.passages == []
    assert embedder.calls == []


def test_accepting_the_profile_answers_the_pending_question():
    quote = CLALIT_VISION
    chat = Chat(
        collect={"assistantMessage": "Confirmed.", "profile": {}, "missing": [], "confirmed": True},
        qa={
            "answer": quote,
            "citations": [{"file": "optometry_services.html", "service": "בדיקות ראייה", "tier": "זהב", "quote": quote}],
            "supported": True,
            "membershipChangeRequested": False,
        }
    )
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "yes",
                "pendingQuestion": "בדיקות ראייה",
                "profile": member(),
                "history": [
                    {"role": "assistant", "content": "Please confirm these details, or name a correction.\nFirst name: Yael"},
                    {"role": "user", "content": "בדיקות ראייה"},
                ],
            },
            chat=chat,
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert result.pending_question == ""
    assert CLALIT_VISION in _texts(result)
    assert len(result.passages) < 10
    blob = "\n".join(json.dumps(messages, ensure_ascii=False) for _, messages in chat.calls)
    assert "Answer this question: בדיקות ראייה" in blob
    assert embedder.calls


def test_accepting_without_a_pending_question_does_not_retrieve():
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "yes",
                "profile": member(),
                "history": [{"role": "assistant", "content": "Please confirm these details, or name a correction.\nFirst name: Yael"}],
            },
            chat=Chat(collect={"assistantMessage": "The details are confirmed.", "profile": {}, "missing": [], "confirmed": True}),
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert result.pending_question == ""
    assert result.passages == []
    assert embedder.calls == []
    assert "confirmed" in result.assistant_message.casefold()
    assert "First name: Yael" in result.assistant_message
    assert "Health fund: Clalit" in result.assistant_message
    assert "cardNumber" not in result.profile
    assert "idNumber" not in result.profile
    kept = retain_profile(member(), result.profile)
    assert kept["cardNumber"] == "111111111"
    assert kept["idNumber"] == "123456782"
    assert kept["firstName"] == "Yael"
    follow = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "what are my benefits",
                "profile": kept,
                "history": [],
            },
            chat=Chat(),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert follow.phase == "qa"
    assert follow.confirmed is True
    assert follow.missing == []
    assert "does not support" not in follow.assistant_message
    assert "free" in follow.assistant_message.casefold()
    assert not re.search(r"[\u0590-\u05FF]", follow.assistant_message)
    assert follow.assistant_message.count("\n") >= 30


def test_an_unclear_confirmation_stays_on_review():
    embedder = Embedder()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "huh?",
                "pendingQuestion": "בדיקות ראייה",
                "profile": member(),
                "history": [],
            },
            chat=Chat(collect={"assistantMessage": "Please confirm the details or name a change.", "profile": {}, "missing": [], "confirmed": False}),
            embedder=embedder,
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.pending_question == "בדיקות ראייה"
    assert result.passages == []
    assert embedder.calls == []
    assert "confirm" in result.assistant_message.casefold()


def test_a_correction_clears_confirmation():
    chat = Chat(collect={"assistantMessage": "Updated.", "profile": {"lastName": "Cohen"}, "missing": [], "confirmed": True})
    result = asyncio.run(
        handle_chat(
            {"phase": "confirm", "confirmed": True, "language": "en", "message": "my last name is Cohen", "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.confirmed is False
    assert result.profile["lastName"] == "Cohen"
    assert result.passages == []
    assert all(deployment == MINI_DEPLOYMENT for deployment, _ in chat.calls)


def test_a_review_correction_is_saved_when_the_model_leaves_the_profile_unchanged():
    shown = confirmation_message(member(), "en")
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "my last name is Cohen",
                "profile": member(),
                "history": [{"role": "assistant", "content": shown}],
            },
            chat=Chat(collect={"assistantMessage": "Please confirm these details.", "profile": {}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.profile["lastName"] == "Cohen"
    assert "Last name: Cohen" in result.assistant_message
    hebrew = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "הגיל 35",
                "profile": member(),
                "history": [{"role": "assistant", "content": confirmation_message(member(), "he")}],
            },
            chat=Chat(collect={"assistantMessage": "אשר את הפרטים האלה.", "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert hebrew.phase == "confirm"
    assert hebrew.profile["age"] == "35"
    assert "גיל: 35" in hebrew.assistant_message
    rejected = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "age 200",
                "profile": member(),
                "history": [{"role": "assistant", "content": shown}],
            },
            chat=Chat(collect={"assistantMessage": "Updated.", "profile": {"age": "200"}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert rejected.phase == "confirm"
    assert rejected.profile["age"] == "40"
    assert "0 to 120" in rejected.assistant_message
    assert "Age: 40" in rejected.assistant_message


def test_naming_a_field_on_review_asks_for_the_new_value():
    shown = confirmation_message(member(), "he")
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "גיל",
                "profile": member(),
                "history": [{"role": "assistant", "content": shown}],
            },
            chat=Chat(collect={"assistantMessage": shown, "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.profile["age"] == "40"
    assert result.assistant_message == "מה הגיל?"
    assert "אשר את הפרטים" not in result.assistant_message
    follow = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "35",
                "profile": member(),
                "history": [{"role": "assistant", "content": "מה הגיל?"}],
            },
            chat=Chat(collect={"assistantMessage": shown, "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert follow.phase == "confirm"
    assert follow.profile["age"] == "35"
    assert "גיל: 35" in follow.assistant_message
    english = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "age",
                "profile": member(),
                "history": [{"role": "assistant", "content": confirmation_message(member(), "en")}],
            },
            chat=Chat(collect={"assistantMessage": "Please confirm these details.", "profile": {}, "missing": [], "confirmed": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert english.assistant_message == "What is your age?"
    assert english.profile["age"] == "40"
    invalid = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "en",
                "message": "200",
                "profile": member(),
                "history": [{"role": "assistant", "content": "What is your age?"}],
            },
            chat=Chat(collect={"assistantMessage": "The details are confirmed.", "profile": {"age": "200"}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert invalid.phase == "confirm"
    assert invalid.confirmed is False
    assert invalid.profile["age"] == "40"
    assert "0 to 120" in invalid.assistant_message
    assert "Please confirm these details" not in invalid.assistant_message
    agreed = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "כן",
                "profile": member(),
                "history": [{"role": "assistant", "content": "מה הגיל?"}],
            },
            chat=Chat(collect={"assistantMessage": "הפרטים אושרו.", "profile": {}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert agreed.phase == "confirm"
    assert agreed.confirmed is False
    assert agreed.profile["age"] == "40"
    assert agreed.assistant_message == "מה הגיל?"
    updated = member()
    updated["age"] = "35"
    reconfirm = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "כן",
                "profile": updated,
                "history": [{"role": "assistant", "content": confirmation_message(updated, "he")}],
            },
            chat=Chat(collect={"assistantMessage": "הפרטים אומתו.", "profile": {"age": "200"}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert reconfirm.phase == "qa"
    assert reconfirm.confirmed is True
    assert reconfirm.profile["age"] == "35"


def test_english_vision_question_uses_the_clalit_gold_sentence():
    quote = CLALIT_VISION
    chat = Chat(
        qa={
            "answer": f"בדיקות ראייה: {quote}",
            "citations": [{"file": "optometry_services.html", "service": "בדיקות ראייה", "tier": "זהב", "quote": quote}],
            "supported": True,
            "membershipChangeRequested": False,
        }
    )
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "vision exam",
                "profile": member(hmo="Clalit", tier="gold"),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert CLALIT_VISION in _texts(result)
    assert MACABI_VISION not in _texts(result)
    assert MEUHEDET_VISION not in _texts(result)
    assert result.outcome == "answered"
    assert result.supported is True


def test_hebrew_service_name_survives_an_embedding_timeout():
    quote = CLALIT_VISION
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "he",
                "message": "בדיקות ראייה",
                "profile": member(),
                "history": [],
            },
            chat=Chat(
                qa={
                    "answer": quote,
                    "citations": [{"file": "optometry_services.html", "service": "בדיקות ראייה", "tier": "זהב", "quote": quote}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(fail=True),
            catalog=CATALOG,
        )
    )
    assert result.outcome == "answered"
    assert CLALIT_VISION in _texts(result)
    assert {passage["fund"] for passage in result.passages} == {"כללית"}
    assert result.supported is True


def test_an_english_question_with_embedding_down_invents_no_discount():
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "hello there", "profile": member(), "history": []},
            chat=Chat(),
            embedder=Embedder(fail=True),
            catalog=CATALOG,
        )
    )
    assert result.outcome == "error"
    assert result.citations == []
    assert "חינם" not in result.assistant_message
    assert "%" not in result.assistant_message


def test_an_open_question_answers_from_the_description_and_then_the_benefit():
    description = "הדרכה לאכילה בריאה והרגלי תזונה מאוזנים"
    benefit = next(
        record.text
        for record in CATALOG.benefits
        if record.service == "תזונה נכונה" and record.fund == "כללית" and record.tier == "זהב"
    )
    chat = Chat(
        qa={
            "answer": benefit,
            "citations": [{"file": "workshops_services.html", "service": "תזונה נכונה", "tier": "זהב", "quote": benefit}],
            "supported": True,
            "membershipChangeRequested": False,
        }
    )
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "he",
                "message": "מה אפשר לומר על תזונה נכונה",
                "profile": member(),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert description in _texts(result)
    assert description in result.assistant_message
    assert benefit in result.assistant_message
    assert "ייעוץ כללי" in result.assistant_message
    assert "what can be said about the topic" in json.dumps(chat.calls[0][1], ensure_ascii=False)
    kept = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "what can you say about proper nutrition",
                "profile": member(),
                "history": [],
            },
            chat=Chat(
                qa={
                    "answer": f"תזונה נכונה: {description}",
                    "citations": [],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert description in _texts(kept)
    priced = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "he",
                "message": "כמה עולה תזונה נכונה",
                "profile": member(),
                "history": [],
            },
            chat=Chat(
                qa={
                    "answer": benefit,
                    "citations": [{"file": "workshops_services.html", "service": "תזונה נכונה", "tier": "זהב", "quote": benefit}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert description not in _texts(priced)
    assert priced.assistant_message == benefit


def test_a_definition_includes_the_introduction_and_the_members_benefits():
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "what is optometry", "profile": member(), "history": []},
            chat=Chat(qa={"answer": "Optometry is eye care.", "citations": [], "supported": True, "membershipChangeRequested": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    kinds = {passage["kind"] for passage in result.passages}
    assert "intro" in kinds
    assert "benefit" in kinds
    assert {passage["fund"] for passage in result.passages if passage["kind"] == "benefit"} == {"כללית"}


def test_pregnancy_matches_the_domain_and_the_workshop():
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "he", "message": "הריון", "profile": member(), "history": []},
            chat=Chat(
                qa={
                    "answer": "מעקב הריון and הריון ולידה are different services.",
                    "citations": [],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    services = {passage["service"] for passage in result.passages}
    assert "הריון ולידה" in services
    assert "מעקב הריון" in services
    assert "הריון ולידה" in result.assistant_message
    assert "מעקב הריון" in result.assistant_message


def test_silver_is_labeled_as_the_other_tier():
    chat = Chat()
    asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "silver", "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    blob = json.dumps(chat.calls[-1][1], ensure_ascii=False)
    assert "[not the member's tier]" in blob
    assert "מכבי" not in blob


def test_a_figure_must_belong_to_the_service_being_answered(tmp_path):
    benefits = [record for record in CATALOG.benefits if record.fund == "כללית" and record.tier == "זהב" and "%" in record.text]
    left = right = None
    number = ""
    for candidate in benefits:
        for other in benefits:
            if candidate.service == other.service or candidate.service in other.service or other.service in candidate.service:
                continue
            extra = set(re.findall(r"(\d+)\s*%", other.text)) - set(re.findall(r"(\d+)\s*%", candidate.text))
            compact = re.sub(r"\s+", "", candidate.text)
            usable = [item for item in extra if item not in compact]
            if usable:
                left, right, number = candidate, other, usable[0]
                break
        if right is not None:
            break
    assert right is not None
    chat = Chat(
        qa={
            "answer": f"{left.service} PROMO {number}%",
            "citations": [
                {"file": left.file, "service": left.service, "tier": "זהב", "quote": left.text},
                {"file": right.file, "service": right.service, "tier": "זהב", "quote": right.text},
            ],
            "supported": True,
            "membershipChangeRequested": False,
        }
    )
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "overview please", "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=tmp_path / "run.log",
            interaction_path=tmp_path / "run-interactions.log",
        )
    )
    assert result.outcome == "refused"
    assert result.supported is False
    assert "PROMO" not in result.assistant_message
    assert "does not support" not in result.assistant_message
    assert result.assistant_message.startswith("Benefits on file:")
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    for token in re.findall(r"\d+", f"{left.text} {right.text}"):
        assert token in result.assistant_message
    assert "\n" in result.assistant_message
    dialogue = json.loads((tmp_path / "run-interactions.log").read_text(encoding="utf-8"))
    assert dialogue["figureRefused"] is True
    assert dialogue["question"] == "overview please"
    assert "PROMO" not in (tmp_path / "run.log").read_text(encoding="utf-8")
    assert len([deployment for deployment, _ in chat.calls if deployment == GPT_DEPLOYMENT]) == 3
    assert not figures_supported(
        f"{left.service} {number}%",
        [
            {"service": left.service, "quote": left.text},
            {"service": right.service, "quote": right.text},
        ],
    )


def test_a_missing_figure_is_the_whole_reply_only_when_no_quote_is_available():
    missing = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "a service that is not listed", "profile": member(), "history": []},
            chat=Chat(qa={"answer": "I cannot find that.", "citations": [], "supported": False, "membershipChangeRequested": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert missing.assistant_message == "The knowledge base does not support that query."
    assert "\n" not in missing.assistant_message
    hebrew = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "he", "message": "שירות שלא קיים", "profile": member(), "history": []},
            chat=Chat(qa={"answer": "אין", "citations": [], "supported": False, "membershipChangeRequested": False}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert hebrew.assistant_message == "מאגר המידע אינו כולל את הנתון הזה."


def test_an_english_service_name_returns_that_benefit():
    filling = next(
        record.text
        for record in CATALOG.benefits
        if record.service == "סתימות" and record.fund == "כללית" and record.tier == "זהב"
    )
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "what are the fillings", "profile": member(), "history": []},
            chat=Chat(
                qa={
                    "answer": "The knowledge base does not support that query.",
                    "citations": [],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert "does not support" not in result.assistant_message
    assert "70%" in result.assistant_message
    assert "70%" in filling
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)


def test_an_english_answer_is_translated_after_the_hebrew_check():
    assert "in the interface language" in COLLECTION_PROMPT
    assert "own line" in QA_PROMPT
    assert "Do not translate the answer in this step" in QA_PROMPT
    assert "Leave no Hebrew letters" in TRANSLATE_PROMPT
    english = json.dumps(qa_messages([], member(), [], "en"), ensure_ascii=False)
    hebrew = json.dumps(qa_messages([], member(), [], "he"), ensure_ascii=False)
    assert "Write the answer in Hebrew" in english
    assert "Write the answer in Hebrew" in hebrew
    assert "Translate it into English." not in english
    quote = CLALIT_VISION
    payload = {
        "answer": f"בדיקות ראייה: {quote}",
        "citations": [{"file": "optometry_services.html", "service": "בדיקות ראייה", "tier": "זהב", "quote": quote}],
        "supported": True,
        "membershipChangeRequested": False,
    }
    english_chat = Chat(qa=payload)
    english_result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "vision exam", "profile": member(), "history": []},
            chat=english_chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert english_result.supported is True
    assert "free" in english_result.assistant_message.casefold()
    assert not re.search(r"[\u0590-\u05FF]", english_result.assistant_message)
    assert len([deployment for deployment, _ in english_chat.calls if deployment == GPT_DEPLOYMENT]) == 2
    hebrew_chat = Chat(qa=payload)
    hebrew_result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "he", "message": "בדיקות ראייה", "profile": member(), "history": []},
            chat=hebrew_chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert quote in hebrew_result.assistant_message
    assert len(hebrew_chat.calls) == 1


def test_a_translation_that_changes_a_figure_is_sent_back():
    record = next(
        item
        for item in CATALOG.benefits
        if item.fund == "כללית" and item.tier == "זהב" and re.search(r"\d{2,}", item.text)
    )

    class Shifted(Chat):
        def __init__(self):
            super().__init__(
                qa={
                    "answer": f"{record.service}: {record.text}",
                    "citations": [{"file": record.file, "service": record.service, "tier": record.tier, "quote": record.text}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            )
            self.translations = 0

        async def complete(self, messages, deployment):
            self.calls.append((deployment, messages))
            blob = "\n".join(str(item.get("content") or "") for item in messages if isinstance(item, dict))
            if "Translate it into English." in blob:
                self.translations += 1
                if self.translations == 1:
                    return {"translation": "Changed benefit: 1% discount"}
                source = str(messages[-1].get("content") or "").split("\n\n", 1)[-1]
                text = source.replace("חינם", "free")
                return {"translation": re.sub(r"[\u0590-\u05FF]+", "benefit", text)}
            return self.qa

    chat = Shifted()
    result = asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": record.service, "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert chat.translations == 1
    assert "could not be translated" not in result.assistant_message
    assert "Changed benefit" in result.assistant_message
    assert "1%" not in result.assistant_message
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    for token in re.findall(r"\d+", record.text):
        assert token in result.assistant_message


def test_hebrew_words_left_in_an_english_answer_are_translated():
    record = next(item for item in CATALOG.benefits if "הנחה" in item.text and item.fund == "כללית" and item.tier == "זהב")

    class Partial(Chat):
        async def complete(self, messages, deployment):
            self.calls.append((deployment, messages))
            blob = "\n".join(str(item.get("content") or "") for item in messages if isinstance(item, dict))
            if "Translate these Hebrew phrases into English." in blob:
                raw = str(messages[-1].get("content") or "").split("\n", 1)[-1]
                phrases = json.loads(raw)
                return {"translations": {phrase: "discount" for phrase in phrases}}
            if "Translate it into English." in blob:
                source = str(messages[-1].get("content") or "").split("\n\n", 1)[-1]

                def keep_discount(match: re.Match) -> str:
                    return match.group(0) if match.group(0) == "הנחה" else "benefit"

                return {"translation": re.sub(r"[\u0590-\u05FF]+", keep_discount, source)}
            return self.qa

    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": record.service,
                "profile": member(),
                "history": [],
            },
            chat=Partial(
                qa={
                    "answer": f"{record.service}: {record.text}",
                    "citations": [{"file": record.file, "service": record.service, "tier": record.tier, "quote": record.text}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert "discount" in result.assistant_message.casefold()
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    for token in re.findall(r"\d+", record.text):
        assert token in result.assistant_message


def test_history_is_capped_and_the_identity_number_is_not_sent_to_the_answer_model():
    history = [{"role": "user" if index % 2 == 0 else "assistant", "content": f"TURN{index} 123456782"} for index in range(14)]
    chat = Chat()
    asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "", "profile": member(), "history": history},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    blob = json.dumps(chat.calls[-1][1], ensure_ascii=False)
    assert "TURN0" not in blob
    assert "TURN13" in blob
    assert "123456782" not in blob
    assert "[id-on-file]" in blob
    assert "Yael" not in blob
    assert "111111111" not in blob


def test_a_second_benefit_question_keeps_the_confirmed_details():
    history = [
        {"role": "assistant", "content": "Please confirm Clalit, gold, and female."},
        {"role": "user", "content": "yes"},
        {"role": "assistant", "content": "The details are confirmed. Ask a benefit question when you are ready."},
        {"role": "user", "content": "what are my benefits"},
        {"role": "assistant", "content": "Vision exams are free."},
    ]
    chat = Chat()
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": False,
                "detailsSet": True,
                "qaStart": 3,
                "language": "en",
                "message": "what about dental",
                "profile": member(),
                "history": history,
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    blob = json.dumps(chat.calls[-1][1], ensure_ascii=False)
    assert result.phase == "qa"
    assert result.confirmed is True
    assert result.assistant_message == "Listed in the citation."
    assert "Please confirm" not in blob
    assert "what about dental" in blob
    assert "what are my benefits" in blob
    assert "already confirmed" in blob
    assert chat.calls[-1][0] == GPT_DEPLOYMENT


def test_a_confirmed_member_is_not_asked_to_confirm_again():
    history = [
        {"role": "assistant", "content": "The details are confirmed. Ask a benefit question when you are ready."},
        {"role": "user", "content": "can you get the discount for fillings with the gold tier?"},
        {"role": "assistant", "content": "The confirmed fund and tier stay in place. A change goes back to collection."},
    ]
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": False,
                "detailsSet": False,
                "language": "en",
                "message": "what are my discounts",
                "profile": member(),
                "history": history,
            },
            chat=Chat(),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert "confirm the saved" not in result.assistant_message.casefold()
    assert "please confirm" not in result.assistant_message.casefold()
    assert "Benefits on file:" in result.assistant_message


def test_overlapping_calls_keep_each_fund(tmp_path):
    async def run():
        shared = Chat(delay=0.05)
        clalit, maccabi = await asyncio.gather(
            handle_chat(
                {"phase": "qa", "confirmed": True, "language": "he", "message": "בדיקות ראייה", "profile": member(), "history": []},
                chat=shared,
                embedder=Embedder(),
                catalog=CATALOG,
                log_path=tmp_path / "a.log",
            ),
            handle_chat(
                {
                    "phase": "qa",
                    "confirmed": True,
                    "language": "he",
                    "message": "בדיקות ראייה",
                    "profile": member(hmo="מכבי"),
                    "history": [],
                },
                chat=shared,
                embedder=Embedder(),
                catalog=CATALOG,
                log_path=tmp_path / "b.log",
            ),
        )
        return clalit, maccabi, shared.peak

    clalit, maccabi, peak = asyncio.run(run())
    assert peak >= 2
    assert clalit.request_id != maccabi.request_id
    assert {passage["fund"] for passage in clalit.passages} == {"כללית"}
    assert {passage["fund"] for passage in maccabi.passages} == {"מכבי"}
    assert MACABI_VISION not in _texts(clalit)
    assert MACABI_VISION in _texts(maccabi)
    assert CLALIT_VISION not in _texts(maccabi)


def test_operational_log_has_no_private_text(tmp_path):
    path = tmp_path / "phase2.log"
    dialogue_path = tmp_path / "phase2-interactions.log"
    message = "ZZUNIQUE question about my sister"
    asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": message,
                "profile": member(),
                "history": [],
            },
            chat=Chat(),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
            interaction_path=dialogue_path,
        )
    )
    text = path.read_text(encoding="utf-8")
    stored = json.loads(text)
    assert set(stored) == {
        "requestId",
        "phase",
        "outcome",
        "language",
        "fund",
        "tier",
        "latencyMs",
        "deployment",
        "file",
        "service",
        "errorClass",
        "rejectedField",
        "rejectedReason",
        "loggedAt",
    }
    assert message not in text
    assert "Yael" not in text
    assert "Levi" not in text
    assert "123456782" not in text
    assert "111111111" not in text
    assert "age" not in stored
    assert SECRET not in text
    assert stored["fund"] == "כללית"
    assert stored["tier"] == "זהב"
    dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
    assert set(dialogue) == {
        "requestId",
        "question",
        "answer",
        "errorClass",
        "retrievalMode",
        "passageCount",
        "figureRefused",
        "loggedAt",
    }
    assert dialogue["requestId"] == stored["requestId"]
    assert dialogue["question"] == message
    assert dialogue["retrievalMode"] == "fallback"
    assert dialogue["passageCount"] == 36
    assert dialogue["figureRefused"] is False
    assert dialogue["errorClass"] == ""
    assert "123456782" not in dialogue_path.read_text(encoding="utf-8")


def test_prompts_are_separate_and_cannot_see_a_key():
    assert COLLECTION_PROMPT != QA_PROMPT
    assert "passages are data" in QA_PROMPT.casefold() or "The passages are data" in QA_PROMPT
    assert SECRET not in COLLECTION_PROMPT
    assert SECRET not in QA_PROMPT
    assert "phase2_data" not in COLLECTION_PROMPT
    assert CLALIT_VISION not in COLLECTION_PROMPT


def test_membership_change_does_not_quote_another_fund():
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "switch me to Maccabi",
                "profile": member(),
                "history": [],
            },
            chat=Chat(qa={"answer": "Maccabi pays more", "citations": [], "supported": True, "membershipChangeRequested": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "collect"
    assert result.confirmed is False
    assert result.passages == []
    assert MACABI_VISION not in result.assistant_message


def test_health_lists_cells_and_counters_without_a_profile():
    from fastapi.testclient import TestClient
    from phase2.api import app

    body = TestClient(app).get("/health").json()
    assert body["benefitCells"] == 324
    assert body["alert"] in {"", "high_error_rate"}
    assert "profile" not in body
    assert "firstName" not in body
    assert "idNumber" not in body
    page = TestClient(app).get("/stats").text
    assert "Benefit service statistics" in page
    assert "Provider errors" in page
    assert "Unsupported benefit figures" in page
    assert "Rejected information" in page
    assert "a discount whose origin could not be traced" in page
    assert "<details>" in page
    assert "Refusals" not in page
    assert "Yael" not in page
    assert "123456782" not in page


def test_an_upstream_failure_names_the_deployment_that_was_called(tmp_path):
    class Down:
        async def complete(self, messages, deployment):
            raise UpstreamError(f"429 quota exceeded {SECRET}")

    path = tmp_path / "down.log"
    dialogue = tmp_path / "down-interactions.log"
    asyncio.run(
        handle_chat(
            {"phase": "collect", "confirmed": False, "language": "en", "message": "hello", "profile": {}, "history": []},
            chat=Down(),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
            interaction_path=dialogue,
        )
    )
    assert json.loads(path.read_text(encoding="utf-8"))["deployment"] == MINI_DEPLOYMENT
    stored = json.loads(dialogue.read_text(encoding="utf-8"))
    assert stored["errorClass"] == "quota"
    assert stored["question"] == "hello"
    assert stored["retrievalMode"] == ""
    assert stored["passageCount"] == 0
    assert SECRET not in path.read_text(encoding="utf-8")
    assert SECRET not in dialogue.read_text(encoding="utf-8")
    qa_path = tmp_path / "qa-down.log"
    asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "hello", "profile": member(), "history": []},
            chat=Down(),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=qa_path,
        )
    )
    assert json.loads(qa_path.read_text(encoding="utf-8"))["deployment"] == GPT_DEPLOYMENT
    assert json.loads(path.read_text(encoding="utf-8"))["errorClass"] == "quota"
    assert "try again later" in json.loads(dialogue.read_text(encoding="utf-8"))["answer"]


def test_provider_failures_ask_for_a_later_retry_and_record_the_class(tmp_path):
    from phase2.ops_log import activity, error_class

    assert error_class(UpstreamError("connection reset by peer")) == "network"
    assert error_class(UpstreamError("403 forbidden")) == "forbidden"
    assert error_class(UpstreamError("maximum context length token limit")) == "quota"
    path = tmp_path / "provider.log"
    dialogue = tmp_path / "provider-interactions.log"

    class Down:
        async def complete(self, messages, deployment):
            raise UpstreamError(f"403 forbidden {SECRET}")

    hebrew = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "לא בטוח",
                "profile": member(),
                "history": [{"role": "assistant", "content": confirmation_message(member(), "he")}],
            },
            chat=Down(),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
            interaction_path=dialogue,
        )
    )
    assert hebrew.phase == "confirm"
    assert hebrew.confirmed is False
    assert "נסה שוב מאוחר יותר" in hebrew.assistant_message
    assert SECRET not in hebrew.assistant_message
    assert hebrew.profile["age"] == "40"
    stored = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert stored["errorClass"] == "forbidden"
    assert stored["outcome"] == "error"
    assert SECRET not in path.read_text(encoding="utf-8")
    assert activity(path)["errorClasses"]["forbidden"] == 1


def test_a_rejected_detail_is_counted_by_field_without_the_value(tmp_path):
    from phase2.api import _stats_page
    from phase2.ops_log import activity

    path = tmp_path / "rejected.log"
    asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "123456789",
                "profile": member(idNumber=""),
                "history": [{"role": "assistant", "content": "What is your identity number?"}],
            },
            chat=Chat(collect={"assistantMessage": "What is your gender?", "profile": {"idNumber": "123456789"}, "missing": ["gender"]}),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
        )
    )
    asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "language": "en",
                "message": "Leumit",
                "profile": member(hmo=""),
                "history": [{"role": "assistant", "content": "What is your health fund?"}],
            },
            chat=Chat(collect={"assistantMessage": "What is your tier?", "profile": {"hmo": "לאומית"}, "missing": ["tier"]}),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
        )
    )
    counted = activity(path)["rejectedFields"]
    assert counted["idNumber"]["checksum"] == 1
    assert counted["hmo"]["not_a_choice"] == 1
    assert "123456789" not in path.read_text(encoding="utf-8")
    assert "Leumit" not in path.read_text(encoding="utf-8")
    page = _stats_page(
        {
            "requests": 5,
            "refusals": 1,
            "fallbacks": 0,
            "errors": 0,
            "latencyMsSum": 0,
            "alert": "",
            "errorClasses": {"quota": 2},
            "rejectedFields": {"idNumber": {"checksum": 3}, "hmo": {"not_a_choice": 2}},
        },
        324,
    )
    assert "The quota or token limit was reached (2)" in page
    assert "Other (0)" in page
    assert "Rejected information</th><td>1</td>" in page
    assert "Figures left off an answer" not in page
    assert "Identity number (3)" not in page
    assert "no particular subject was identified" in page
    assert "knowledge base can be enriched to target more subjects" in page
    assert "hallucinations before they reach the consumer" in page
    assert "poor customer experience" in page
    assert page.index("</table>") < page.index("Fallbacks</h2>") < page.index("no particular subject was identified")
    assert page.index("Rejected information</h2>") < page.index("not written in the quoted benefit")
    assert page.index("Network connection failed (0)") < page.index("The service could not reach the provider.")


def test_an_unclassified_provider_error_is_counted_as_other(tmp_path):
    from phase2.ops_log import activity, record

    path = tmp_path / "phase2.log"
    record(
        "error",
        {
            "requestId": "old",
            "phase": "collect",
            "outcome": "error",
            "language": "he",
            "fund": "",
            "tier": "",
            "latencyMs": 239,
            "deployment": "gpt-4o-mini",
            "file": "",
            "service": "",
        },
        path,
    )
    counted = activity(path)
    assert counted["errors"] == 1
    assert counted["errorClasses"]["other"] == 1
    assert sum(counted["errorClasses"].values()) == counted["errors"]
    old = tmp_path / "old.log"
    old.with_name("old.log.counts.json").write_text(
        '{"requests": 1, "refusals": 0, "fallbacks": 0, "errors": 1, "latencyMsSum": 239, "alertActive": false}',
        encoding="utf-8",
    )
    legacy = activity(old)
    assert legacy["errors"] == 1
    assert legacy["errorClasses"]["other"] == 1
    assert sum(legacy["errorClasses"].values()) == legacy["errors"]


def test_the_ui_has_no_profile_form():
    source = (Path(__file__).resolve().parents[1] / "phase2" / "ui.py").read_text(encoding="utf-8")
    assert "text_input" not in source
    assert "st.form" not in source
    assert "chat_input" in source
    assert "st.sidebar" not in source
    assert "These details stay here" not in source
    assert "stSidebar" in source
    assert "st.status" in source
    assert "status.write" in source
    assert "detailsFinal" in source
    assert "citations" not in source
    assert "Sources" not in source
    assert "/v1/chat/stream" in source
    assert "session_state.history" not in source
    assert "session_state.profile" not in source
    assert "session_state.phase" not in source
    assert "session_state.confirmed" not in source
    assert "session_state.language" not in source
    store = (Path(__file__).resolve().parents[1] / "phase2" / "browser_store" / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "localStorage" in store
    assert "kpmg-phase2-session" in store


def test_the_checksum_is_shared_and_the_turn_is_split():
    root = Path(__file__).resolve().parents[1]
    checksum = (root / "checksum.py").read_text(encoding="utf-8")
    phase1 = (root / "phase1" / "grounding.py").read_text(encoding="utf-8")
    phase2 = (root / "phase2" / "profile.py").read_text(encoding="utf-8")
    handler = (root / "phase2" / "handler.py").read_text(encoding="utf-8")
    assert "product // 10" in checksum
    assert "product // 10" not in phase1
    assert "product // 10" not in phase2
    assert "israeli_id_checksum" in phase1
    assert "israeli_id_checksum" in phase2
    assert "len(digits) == 10" in phase1
    assert "len(digits) != 9" in phase2
    assert "async def handle_chat" in handler
    assert "async def collect_turn" not in handler
    assert "async def answer_turn" not in handler
    assert "async def collect_turn" in (root / "phase2" / "collect.py").read_text(encoding="utf-8")
    assert "async def answer_turn" in (root / "phase2" / "answer.py").read_text(encoding="utf-8")


def test_health_counts_are_read_from_the_operational_log(tmp_path):
    path = tmp_path / "phase2.log"
    body = {
        "phase": "qa",
        "confirmed": True,
        "language": "en",
        "message": "something unlisted",
        "profile": member(),
        "history": [],
    }
    for _ in range(2):
        asyncio.run(handle_chat(body, chat=Chat(), embedder=Embedder(), catalog=CATALOG, log_path=path))
    fields = {
        "requestId": "extra",
        "phase": "qa",
        "outcome": "answered",
        "language": "en",
        "fund": "כללית",
        "tier": "זהב",
        "latencyMs": 1,
        "deployment": "gpt-4o",
        "file": "",
        "service": "",
    }
    record("refused", fields, path)
    record("error", fields, path)
    counts = snapshot(path)
    assert counts == {"requests": 4, "refusals": 1, "fallbacks": 2, "errors": 1}
    assert snapshot(path) == counts


def test_catalog_vectors_are_shared_and_the_question_is_not_stored(tmp_path):
    from phase2.retrieve import order_passages
    from phase2.vectors import load_catalog_vectors, save_catalog_vector

    path = tmp_path / "phase2-vectors.json"
    chosen = [record for record in CATALOG.benefits if record.fund == "כללית" and record.tier == "זהב"][:2]
    allowed = {record.sentence() for record in CATALOG.records}
    question = "how much is a vision exam for my sister Yael"
    catalog_vectors: dict = {}

    def remember(text, vector):
        save_catalog_vector(path, text, vector, allowed)

    embedder = Embedder()
    asyncio.run(order_passages(chosen, question, embedder, catalog_vectors, remember))
    stored = path.read_text(encoding="utf-8")
    assert question not in stored
    assert "Yael" not in stored
    loaded = load_catalog_vectors(path, allowed)
    assert set(loaded) == {record.sentence() for record in chosen}
    save_catalog_vector(path, question, [0.5, 0.5], allowed)
    assert question not in path.read_text(encoding="utf-8")
    again = Embedder()
    asyncio.run(order_passages(chosen, question, again, loaded, remember))
    assert again.calls == [question]


def test_a_confirmation_request_is_not_sent_twice():
    chat = Chat(collect={"assistantMessage": "Please confirm Clalit and gold.", "profile": {}, "missing": [], "confirmed": False})
    result = asyncio.run(
        handle_chat(
            {"phase": "collect", "confirmed": False, "language": "en", "message": "that is me", "profile": member(), "history": []},
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert len(chat.calls) == 1
    assert result.phase == "confirm"
    assert "confirm" in result.assistant_message.casefold()


def test_catalog_sentences_are_embedded_in_one_batch(tmp_path):
    from phase2.retrieve import order_passages
    from phase2.vectors import save_catalog_vector

    class Batch(Embedder):
        def __init__(self):
            super().__init__()
            self.batches = []

        async def embed_many(self, texts):
            self.batches.append(list(texts))
            vectors = []
            for text in texts:
                vectors.append(await Embedder.embed(self, text))
            return vectors

    path = tmp_path / "phase2-vectors.json"
    chosen = [record for record in CATALOG.benefits if record.fund == "כללית" and record.tier == "זהב"][:3]
    allowed = {record.sentence() for record in CATALOG.records}
    question = "vision exam for my sister Yael"

    def remember(text, vector):
        save_catalog_vector(path, text, vector, allowed)

    embedder = Batch()
    asyncio.run(order_passages(chosen, question, embedder, {}, remember))
    assert embedder.batches == [[question, *(record.sentence() for record in chosen)]]
    stored = path.read_text(encoding="utf-8")
    assert question not in stored
    assert "Yael" not in stored


def test_a_turn_names_each_stage_and_still_writes_the_log(tmp_path):
    stages = []

    async def progress(stage):
        stages.append(stage)

    path = tmp_path / "phase2.log"
    asyncio.run(
        handle_chat(
            {"phase": "qa", "confirmed": True, "language": "en", "message": "hello there", "profile": member(), "history": []},
            chat=Chat(),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
            progress=progress,
        )
    )
    assert stages[0] == "retrieve"
    assert "order" in stages
    assert "answer" in stages
    assert stages[-1] == "log"
    assert path.exists()


def test_log_rotation_keeps_the_counters_and_metrics_omit_the_profile(tmp_path):
    from phase2.ops_log import metrics_text

    path = tmp_path / "phase2.log"
    entry = {
        "requestId": "1",
        "phase": "qa",
        "outcome": "answered",
        "language": "en",
        "fund": "כללית",
        "tier": "זהב",
        "latencyMs": 5,
        "deployment": "gpt-4o",
        "file": "",
        "service": "",
    }
    for index in range(4):
        record("answered", {**entry, "requestId": str(index)}, path, max_bytes=220)
    record("error", {**entry, "requestId": "4", "outcome": "error"}, path, max_bytes=220)
    record("error", {**entry, "requestId": "5", "outcome": "error"}, path, max_bytes=220)
    counts = snapshot(path)
    assert counts == {"requests": 6, "refusals": 0, "fallbacks": 0, "errors": 2}
    assert len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]) < 6
    assert (path.parent / "phase2.log.1").exists()
    text = metrics_text(path, cells=324)
    assert "phase2_requests_total 6" in text
    assert "phase2_alert_high_error_rate 1" in text
    assert "phase2_benefit_cells 324" in text
    assert "Yael" not in text
    assert "123456782" not in text
    rotated = path.parent / "phase2.log.1"
    old = time.time() - (15 * 24 * 60 * 60)
    os.utime(rotated, (old, old))
    record("answered", {**entry, "requestId": "6"}, path, max_bytes=10_000_000)
    assert not rotated.exists()
    assert snapshot(path)["requests"] == 7
    alerts = path.parent / "phase2-alerts.log"
    alert_lines = [line for line in alerts.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(alert_lines) == 1
    alert = json.loads(alert_lines[0])
    assert alert == {"alert": "high_error_rate", "requests": 6, "errors": 2}
    assert "Yael" not in alerts.read_text(encoding="utf-8")
    assert "123456782" not in alerts.read_text(encoding="utf-8")
    assert "כללית" not in alerts.read_text(encoding="utf-8")


def test_logging_stops_at_100_errors_or_24_hours(tmp_path):
    from phase2.ops_log import ERROR_MESSAGE_KEEP, record_interaction

    path = tmp_path / "phase2.log"
    entry = {
        "requestId": "1",
        "phase": "qa",
        "outcome": "answered",
        "language": "en",
        "fund": "",
        "tier": "",
        "latencyMs": 1,
        "deployment": "gpt-4o",
        "file": "",
        "service": "",
    }
    old = int(time.time()) - (25 * 60 * 60)
    record("answered", {**entry, "requestId": "old", "loggedAt": old}, path)
    record("error", {**entry, "requestId": "old-error", "outcome": "error", "errorClass": "timeout", "loggedAt": old}, path)
    record("error", {**entry, "requestId": "new-error", "outcome": "error", "errorClass": "quota"}, path)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [line["requestId"] for line in lines] == ["new-error"]
    assert snapshot(path)["requests"] == 3
    assert snapshot(path)["errors"] == 2
    fresh = int(time.time())
    for index in range(ERROR_MESSAGE_KEEP + 1):
        record(
            "error",
            {**entry, "requestId": f"e{index}", "outcome": "error", "errorClass": "network", "loggedAt": fresh + index},
            path,
        )
    kept = [json.loads(line)["requestId"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert kept == [f"e{index}" for index in range(1, ERROR_MESSAGE_KEEP + 1)]
    assert "new-error" not in kept
    dialogue = tmp_path / "phase2-interactions.log"
    record_interaction({"requestId": "old", "question": "q", "answer": "a", "errorClass": "quota", "loggedAt": old}, dialogue)
    record_interaction({"requestId": "new", "question": "q2", "answer": "a2", "errorClass": ""}, dialogue)
    stored = [json.loads(line)["requestId"] for line in dialogue.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert stored == ["new"]


def test_a_failed_translation_is_logged_and_leaves_no_hebrew(tmp_path):
    class DownTranslate(Chat):
        async def complete(self, messages, deployment):
            self.calls.append((deployment, messages))
            blob = "\n".join(str(item.get("content") or "") for item in messages if isinstance(item, dict))
            if "Translate it into English." in blob or "Translate these Hebrew phrases into English." in blob:
                raise UpstreamError("timeout while translating")
            return self.qa

    path = tmp_path / "phase2.log"
    dialogue = tmp_path / "phase2-interactions.log"
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "vision exam",
                "profile": member(),
                "history": [],
            },
            chat=DownTranslate(
                qa={
                    "answer": f"בדיקות ראייה: {CLALIT_VISION}",
                    "citations": [{"file": "optometry_services.html", "service": "בדיקות ראייה", "tier": "זהב", "quote": CLALIT_VISION}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
            log_path=path,
            interaction_path=dialogue,
        )
    )
    assert result.outcome == "answered"
    assert "free" in result.assistant_message.casefold()
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    assert "timeout while translating" not in result.assistant_message
    operational = json.loads(path.read_text(encoding="utf-8"))
    stored = json.loads(dialogue.read_text(encoding="utf-8"))
    assert operational["requestId"] == stored["requestId"]
    assert stored["errorClass"] == "timeout"
    assert "timeout while translating" not in path.read_text(encoding="utf-8")
    assert "timeout while translating" not in dialogue.read_text(encoding="utf-8")


def test_a_phrase_translation_that_returns_nothing_drops_the_hebrew(tmp_path):
    record_row = next(item for item in CATALOG.benefits if "הנחה" in item.text and item.fund == "כללית" and item.tier == "זהב")

    class EmptyPhrases(Chat):
        async def complete(self, messages, deployment):
            self.calls.append((deployment, messages))
            blob = "\n".join(str(item.get("content") or "") for item in messages if isinstance(item, dict))
            if "Translate these Hebrew phrases into English." in blob:
                return {"translations": {}}
            if "Translate it into English." in blob:
                source = str(messages[-1].get("content") or "").split("\n\n", 1)[-1]
                return {"translation": source}
            return self.qa

    dialogue = tmp_path / "phase2-interactions.log"
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": record_row.service,
                "profile": member(),
                "history": [],
            },
            chat=EmptyPhrases(
                qa={
                    "answer": f"{record_row.service}: {record_row.text}",
                    "citations": [{"file": record_row.file, "service": record_row.service, "tier": record_row.tier, "quote": record_row.text}],
                    "supported": True,
                    "membershipChangeRequested": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
            interaction_path=dialogue,
        )
    )
    assert not re.search(r"[\u0590-\u05FF]", result.assistant_message)
    assert "discount" in result.assistant_message.casefold()
    assert "this benefit" not in result.assistant_message.casefold()
    assert "coverage" not in result.assistant_message.casefold()
    for token in re.findall(r"\d+", record_row.text):
        assert token in result.assistant_message
    assert json.loads(dialogue.read_text(encoding="utf-8"))["errorClass"] == "translation"


def test_the_prompt_owns_the_invite_and_the_refusal():
    from phase2.prompts import collection_messages

    english_note = json.dumps(collection_messages([], member(), [], "en"), ensure_ascii=False)
    hebrew_note = json.dumps(collection_messages([], member(), [], "he"), ensure_ascii=False)
    assert "Respond only in English" in english_note
    assert "Respond only in Hebrew" in hebrew_note
    assert "Leave confirmed false" in english_note
    assert INVITE["en"] not in english_note
    assert INVITE["he"] not in hebrew_note
    assert "Choose male, female, or other." in english_note
    assert "בחר זכר, נקבה, או אחר." in hebrew_note
    assert "בחר זכר, נקבה, או אחר." not in english_note
    assert NO_FIGURE["he"] in QA_PROMPT
    assert NO_FIGURE["en"] not in QA_PROMPT
    assert "listBenefits" in QA_PROMPT
    assert "A second call happens only when" in COLLECTION_PROMPT
    result = asyncio.run(
        handle_chat(
            {
                "phase": "confirm",
                "confirmed": True,
                "language": "he",
                "message": "זהב",
                "profile": member(),
                "history": [],
            },
            chat=Chat(collect={"assistantMessage": "הפרטים אושרו. אפשר לשאול על הטבה.", "profile": {}, "missing": [], "confirmed": True}),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "confirm"
    assert result.confirmed is False
    assert result.assistant_message.startswith("אשר את הפרטים האלה, או ציין מה לשנות.")
    assert "קופת חולים: כללית" in result.assistant_message
    assert "רובד: זהב" in result.assistant_message
    assert "מין: נקבה" in result.assistant_message
    assert "מספר זהות: 123456782" in result.assistant_message
    assert not result.assistant_message.startswith("הפרטים אושרו")


def test_a_missed_alias_can_use_the_nearest_member_service(tmp_path):
    class Decisive(Embedder):
        async def embed(self, text: str) -> list[float]:
            self.calls.append(text)
            if "orthodontics" in text.casefold() or "יישור שיניים" in text:
                return [1.0, 0.0, 0.0]
            if "סתימות" in text:
                return [0.0, 1.0, 0.0]
            return [0.0, 0.0, 1.0]

    dialogue = tmp_path / "phase2-interactions.log"
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "orthodontics please",
                "profile": member(),
                "history": [],
            },
            chat=Chat(),
            embedder=Decisive(),
            catalog=CATALOG,
            interaction_path=dialogue,
        )
    )
    services = {passage["service"] for passage in result.passages if passage["kind"] == "benefit"}
    assert services == {"יישור שיניים"}
    assert json.loads(dialogue.read_text(encoding="utf-8"))["retrievalMode"] == "nearest"
    assert len(result.passages) < 10


def test_the_design_note_names_the_three_phases():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "readme.md").read_text(encoding="utf-8")
    design = (root / "phase2" / "DESIGN.md").read_text(encoding="utf-8")
    assert "streamlit run phase1/app.py" in readme
    assert "uvicorn phase2.api:app" in readme
    assert "streamlit run phase2/ui.py" in readme
    assert "detailsFinal" in design
    assert "PHASE2_ALERT_URL" in design


def test_a_saved_flag_keeps_qa_without_the_confirmation_sentence():
    history = [
        {"role": "assistant", "content": "Saved.", "detailsFinal": True},
        {"role": "user", "content": "vision exam"},
        {"role": "assistant", "content": "Vision exams are free."},
    ]
    result = asyncio.run(
        handle_chat(
            {
                "phase": "collect",
                "confirmed": False,
                "detailsSet": False,
                "language": "en",
                "message": "what about dental",
                "profile": member(),
                "history": history,
            },
            chat=Chat(),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.phase == "qa"
    assert result.confirmed is True
    assert result.assistant_message == "Listed in the citation."


def test_hebrew_coverage_lists_the_benefits_when_the_model_skips_the_flag():
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "he",
                "message": "מה הכיסוי שלך",
                "profile": member(),
                "history": [],
            },
            chat=Chat(
                qa={
                    "answer": "אין",
                    "citations": [],
                    "supported": False,
                    "membershipChangeRequested": False,
                    "listBenefits": False,
                }
            ),
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.assistant_message.startswith("הטבות מהמקור:")
    assert result.assistant_message.count("\n") >= 30
    assert "כללית" in "\n".join(passage["fund"] for passage in result.passages)


def test_list_benefits_is_read_after_the_model_answers():
    chat = Chat(
        qa={
            "answer": "Listed in the citation.",
            "citations": [],
            "supported": True,
            "membershipChangeRequested": False,
            "listBenefits": True,
        }
    )
    result = asyncio.run(
        handle_chat(
            {
                "phase": "qa",
                "confirmed": True,
                "language": "en",
                "message": "show the catalog",
                "profile": member(),
                "history": [],
            },
            chat=chat,
            embedder=Embedder(),
            catalog=CATALOG,
        )
    )
    assert result.assistant_message.startswith("Benefits on file:")
    assert any(deployment == GPT_DEPLOYMENT for deployment, _ in chat.calls)
