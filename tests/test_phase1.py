import inspect
import json
import os

import fitz
import pytest

from phase1.errors import UpstreamFailure
from phase1.layout_types import LayoutDocument, OcrWord, SelectionMark
from phase1.prompt import SYSTEM_PROMPT, build_messages, system_prompt
from phase1.schema import get_path
from phase1.reply_schema import accept_reply
from phase1.schema import empty_fields
from phase1.samples import (
    CLALIT_BOX,
    FACTORY_BOX,
    FEMALE_BOX,
    LEUMIT_BOX,
    MACCABI_BOX,
    MALE_BOX,
    NO_VEHICLE_BOX,
    OTHER_BOX,
    RAW_PDF,
    ROAD_WORK_BOX,
    expected_extraction,
    generate_all,
    reliability_cases,
)
from phase1.scenarios import SECRET_DI, SECRET_OA, ScriptedChat, ScriptedLayout, _credentials, _layout, _tiny_pdf, run_offline
from phase1.samples import materialize, HEBREW_COMPLETE
from phase1.pipeline import extract_document
from phase1.schema import leaf_paths
from phase1.credentials import from_env
from phase1.grounding import match_confidence
from phase1.scoring import CLEAR_IMAGE, advice, compare_to_expected
from phase1.stats_store import load_runs, mailto_link, record_run, share_body


def test_faint_digits_and_doctor_line_digit_misreads_leave_the_transcription():
    words = [
        OcrWord("717", 0.58, 1, 4.0, 10.4, x0=3.3, y0=10.2, x1=4.0, y1=10.5),
        OcrWord("7719", 0.80, 1, 5.0, 10.4, x0=4.4, y0=10.2, x1=5.2, y1=10.5),
        OcrWord("65", 0.65, 1, 2.0, 4.0, x0=1.7, y0=3.9, x1=2.2, y1=4.1),
        OcrWord("097656054", 0.69, 1, 4.9, 5.3, x0=4.5, y0=5.1, x1=5.6, y1=5.4),
        OcrWord("123456782", 0.90, 1, 2.0, 2.0, x0=1.0, y0=1.8, x1=2.8, y1=2.1),
        OcrWord("מהות", 0.99, 1, 6.5, 10.4, x0=6.0, y0=10.2, x1=7.0, y1=10.5),
    ]
    trace: list = []
    extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות\n717\n7719\n65\n097656054\n123456782",
                words=words,
                languages=["he"],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
        trace=trace,
    )
    transcription = next(
        step["transcription"]
        for step in trace
        if step["step"] == "receive the Document Intelligence (OCR) transcription"
    )
    assert "717" not in transcription
    assert "7719" not in transcription
    assert "65" in transcription
    assert "097656054" in transcription
    assert "123456782" in transcription
    assert "מהות" in transcription


def test_offline_behavior():
    reports = run_offline()
    assert [item["name"] for item in reports] == [
        "clear_hebrew",
        "faint_id_dropped_from_ocr",
        "invalid_id_kept_and_reported",
        "unmatched_value_blanked",
        "unreadable_page_asks_for_a_clearer_image",
        "hebrew_output_keys",
        "only_pdf_and_jpg",
    ]


def test_schema_has_the_assignment_leaves():
    assert len(leaf_paths()) == 35


def test_prompt_follows_the_interface_language():
    layout = LayoutDocument(markdown="שם משפחה טננהוים", words=[], selection_marks=[], languages=["he"])
    hebrew = build_messages(layout, "he")
    english = build_messages(layout, "en")
    assert hebrew[0]["content"] == system_prompt("he")
    assert "שם משפחה" in hebrew[0]["content"]
    assert "קיימת" in hebrew[0]["content"]
    assert "ה-X המודפס" in hebrew[0]["content"]
    assert "X printed beside" in english[0]["content"]
    assert "selected mark or a drawn signature" not in english[0]["content"]
    assert '"שם משפחה"' in hebrew[1]["content"]
    assert english[0]["content"] == SYSTEM_PROMPT
    assert "lastName" in english[1]["content"]
    assert "שם משפחה" not in english[0]["content"]
    hebrew_reply = {
        "detectedLanguage": "he",
        "fields": {"שם משפחה": "טננהוים", "חתימה": "קיימת"},
        "evidence": {"שם משפחה": "טננהוים"},
    }
    accepted = accept_reply(hebrew_reply)
    assert accepted["fields"]["lastName"] == "טננהוים"
    assert accepted["evidence"]["lastName"] == "טננהוים"


def test_prompt_builder_has_no_credential_argument():
    parameters = inspect.signature(build_messages).parameters
    assert "credentials" not in parameters
    assert "api_key" not in parameters


def test_low_score_advice_mentions_a_clearer_image():
    messages = advice("en", 0.5, 0.5, [{"field": "idNumber", "source": "ocr", "reason": "low_confidence"}])
    assert messages[0] == "Completeness and accuracy can be improved by submitting a clearer image."
    assert advice("en", 0.95, 0.95, []) == []


def test_generated_pdfs_carry_their_gold(tmp_path):
    paths = generate_all(tmp_path)
    names = {path.name for path in paths}
    assert {
        "hebrew_complete.pdf",
        "english_complete.pdf",
        "hebrew_partial.pdf",
        "hebrew_degraded.jpg",
        "blank_template.pdf",
        "signature_line_empty.pdf",
        "signature_check_on_x.pdf",
        "section5_blank.pdf",
    } <= names
    assert len(reliability_cases()) == 10
    gold = json.loads((tmp_path / "hebrew_complete.gold.json").read_text(encoding="utf-8"))
    assert gold["idNumber"] == "123456782"
    english = json.loads((tmp_path / "english_complete.gold.json").read_text(encoding="utf-8"))
    assert english["lastName"] == "Cohen"
    assert english["gender"] == "זכר"
    assert english["accidentLocation"] == "Waiter"
    assert english["medicalInstitutionFields"]["healthFundMember"] == "מכבי"
    assert english["accidentDescription"] == "I slipped on a wet floor"
    assert english["medicalInstitutionFields"]["natureOfAccident"] == "Fall"
    assert english["signature"] == ""
    assert gold["address"]["poBox"] == ""
    assert (tmp_path / "hebrew_degraded.jpg").read_bytes().startswith(b"\xff\xd8")
    written = json.loads((tmp_path / "hebrew_complete.written.json").read_text(encoding="utf-8"))
    assert written["medicalInstitutionFields"]["natureOfAccident"] == "נפילה"
    assert written["medicalInstitutionFields"]["medicalDiagnoses"] == "חתך"
    assert written["signature"] == "present"
    assert written["accidentDescription"] == "החלקתי על רצפה רטובה"
    assert gold["medicalInstitutionFields"]["natureOfAccident"] == ""
    assert gold["medicalInstitutionFields"]["medicalDiagnoses"] == ""
    assert gold["signature"] == ""
    assert gold["accidentDescription"] == "החלקתי על רצפה בטובה"
    degraded_written = json.loads((tmp_path / "hebrew_degraded.written.json").read_text(encoding="utf-8"))
    degraded_gold = json.loads((tmp_path / "hebrew_degraded.gold.json").read_text(encoding="utf-8"))
    assert degraded_written == written
    assert degraded_gold == empty_fields()
    partial = json.loads((tmp_path / "hebrew_partial.gold.json").read_text(encoding="utf-8"))
    assert partial["mobilePhone"] == ""
    assert partial["lastName"] == "טננהוים"
    for case in reliability_cases():
        expected_path = tmp_path / f"{case['name']}.gold.json"
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        mode = case.get("signature_mode")
        if mode is None and case["fields"]["signature"] == "present":
            mode = "scribble"
        assert expected == expected_extraction(case["fields"], signature_mode=mode)
        assert (tmp_path / f"{case['name']}.pdf").is_file()
    blank = json.loads((tmp_path / "blank_template.gold.json").read_text(encoding="utf-8"))
    assert blank == empty_fields()
    assert blank["signature"] == ""
    empty_line = json.loads((tmp_path / "signature_line_empty.gold.json").read_text(encoding="utf-8"))
    on_x = json.loads((tmp_path / "signature_check_on_x.gold.json").read_text(encoding="utf-8"))
    assert empty_line == on_x
    assert empty_line["signature"] == ""
    assert empty_line["gender"] == "זכר"
    assert empty_line["idNumber"] == "123456782"
    assert empty_line["landlinePhone"] == "035551212"
    assert empty_line["mobilePhone"] == "0502474947"
    assert empty_line["accidentLocation"] == "מלצרות"
    assert empty_line["medicalInstitutionFields"]["healthFundMember"] == "מכבי"
    assert empty_line["medicalInstitutionFields"]["natureOfAccident"] == ""
    assert empty_line["medicalInstitutionFields"]["medicalDiagnoses"] == ""
    assert "717" in (tmp_path / "hebrew_complete.notes.json").read_text(encoding="utf-8")
    assert (tmp_path / "signature_check_on_x.notes.json").is_file()
    assert not (tmp_path / "english_complete.notes.json").exists()
    assert not (tmp_path / "hebrew_partial.notes.json").exists()
    named = json.loads((tmp_path / "signature_name_on_line.gold.json").read_text(encoding="utf-8"))
    assert named["signature"] == "present"
    assert named["gender"] == "זכר"
    assert named["idNumber"] == empty_line["idNumber"]
    assert named["dateOfBirth"] == empty_line["dateOfBirth"]
    other = json.loads((tmp_path / "signature_other_name.gold.json").read_text(encoding="utf-8"))
    assert other["lastName"] == "כהן"
    assert other["firstName"] == "דנה"
    assert other["signature"] == "present"
    assert other["gender"] == "זכר"
    assert other["idNumber"] == "123456782"
    assert other["address"]["city"] == "אבן יהודה"
    assert "000000000" not in other["accidentDescription"]
    variants = json.loads((tmp_path / "field_variants.gold.json").read_text(encoding="utf-8"))
    assert variants["gender"] == "נקבה"
    assert variants["signature"] == ""
    assert variants["idNumber"] == "002000008"
    assert variants["medicalInstitutionFields"]["natureOfAccident"] == ""
    assert variants["medicalInstitutionFields"]["medicalDiagnoses"] == ""
    edges = json.loads((tmp_path / "field_edge_cases.gold.json").read_text(encoding="utf-8"))
    assert edges["idNumber"] == "022456120"
    assert edges["dateOfInjury"] == {"day": "31", "month": "02", "year": "2020"}
    mixed = json.loads((tmp_path / "field_mixed.gold.json").read_text(encoding="utf-8"))
    assert mixed["address"]["city"] == "Tel Aviv"
    assert "000000000" in mixed["accidentDescription"]
    assert mixed["signature"] == ""
    clinic = json.loads((tmp_path / "section5_blank.gold.json").read_text(encoding="utf-8"))
    assert clinic["idNumber"] == "12345678"
    assert clinic["accidentLocation"] == "מלצרות"
    assert clinic["medicalInstitutionFields"]["healthFundMember"] == ""
    assert clinic["medicalInstitutionFields"]["natureOfAccident"] == ""
    two = json.loads((tmp_path / "checkboxes_two_selected.gold.json").read_text(encoding="utf-8"))
    assert two["gender"] == ""
    assert two["accidentLocation"] == "מלצרות"
    assert two["medicalInstitutionFields"]["healthFundMember"] == ""
    underline = fitz.Rect(60, 632, 172, 670)
    printed_x = fitz.Rect(176, 640, 205, 675)
    assert _clip_delta(tmp_path / "signature_line_empty.pdf", underline) < 30
    assert _clip_delta(tmp_path / "signature_line_empty.pdf", printed_x) < 30
    assert _clip_delta(tmp_path / "hebrew_complete.pdf", underline) > 200
    assert _clip_delta(tmp_path / "hebrew_complete.pdf", printed_x) < 30
    assert _clip_delta(tmp_path / "signature_name_on_line.pdf", underline) > 200
    assert _clip_delta(tmp_path / "signature_name_on_line.pdf", printed_x) < 30
    assert _clip_delta(tmp_path / "signature_check_on_x.pdf", underline) < 30
    assert _clip_delta(tmp_path / "signature_check_on_x.pdf", printed_x) > 50
    assert _box_changed(tmp_path / "signature_line_empty.pdf", MALE_BOX)
    assert not _box_changed(tmp_path / "signature_line_empty.pdf", FEMALE_BOX)
    assert _box_changed(tmp_path / "signature_line_empty.pdf", FACTORY_BOX)
    assert _box_changed(tmp_path / "signature_line_empty.pdf", MACCABI_BOX)
    assert _box_changed(tmp_path / "field_variants.pdf", FEMALE_BOX)
    assert _box_changed(tmp_path / "field_variants.pdf", OTHER_BOX)
    assert _box_changed(tmp_path / "field_variants.pdf", LEUMIT_BOX)
    assert _box_changed(tmp_path / "field_edge_cases.pdf", ROAD_WORK_BOX)
    assert _box_changed(tmp_path / "field_edge_cases.pdf", CLALIT_BOX)
    assert _box_changed(tmp_path / "section5_blank.pdf", NO_VEHICLE_BOX)
    assert not _box_changed(tmp_path / "section5_blank.pdf", MACCABI_BOX)
    assert not _box_changed(tmp_path / "checkboxes_none.pdf", MALE_BOX)
    assert _box_changed(tmp_path / "checkboxes_two_selected.pdf", MALE_BOX)
    assert _box_changed(tmp_path / "checkboxes_two_selected.pdf", FEMALE_BOX)


def _clip_delta(path, clip) -> int:
    raw = fitz.open(RAW_PDF)
    document = fitz.open(path)
    matrix = fitz.Matrix(2, 2)
    before = raw[0].get_pixmap(matrix=matrix, clip=clip, alpha=False).samples
    after = document[0].get_pixmap(matrix=matrix, clip=clip, alpha=False).samples
    raw.close()
    document.close()
    return sum(left != right for left, right in zip(before, after))


def _box_changed(path, origin) -> bool:
    clip = fitz.Rect(origin[0] - 1, origin[1] - 1, origin[0] + 16, origin[1] + 18)
    return _clip_delta(path, clip) > 40


def test_credentials_are_read_from_the_shell_only(tmp_path, monkeypatch):
    secret = "super-secret-live-key"
    (tmp_path / ".env").write_text(
        "AZURE_OPENAI_API_KEY=from-dotenv\nAZURE_DOCUMENT_INTELLIGENCE_KEY=from-dotenv\n",
        encoding="utf-8",
    )
    (tmp_path / "azure.json").write_text(
        json.dumps({"openai_key": secret, "document_intelligence_key": secret}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in (
        "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT",
        "AZURE_DOCUMENT_INTELLIGENCE_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_GPT_DEPLOYMENT",
    ):
        monkeypatch.delenv(name, raising=False)
    empty = from_env()
    assert empty.openai_key == ""
    assert empty.document_intelligence_key == ""
    assert "AZURE_OPENAI_API_KEY" in empty.missing()
    monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", "https://di.example")
    monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", "shell-di")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://oa.example")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "shell-oa")
    monkeypatch.setenv("AZURE_OPENAI_GPT_DEPLOYMENT", "gpt-4o")
    loaded = from_env()
    assert loaded.missing() == []
    assert loaded.document_intelligence_key == "shell-di"
    assert loaded.openai_key == "shell-oa"
    assert loaded.openai_key != secret


def test_compare_to_expected_scores_accuracy_and_precision():
    expected = empty_fields()
    expected["idNumber"] = "002000008"
    expected["dateOfBirth"]["day"] = "02"
    expected["mobilePhone"] = "0502474947"
    perfect = compare_to_expected(expected, expected)
    assert perfect["accuracy"] == 1
    assert perfect["precision"] == 1
    assert perfect["recall"] == 1
    assert perfect["mismatches"] == []
    predicted = empty_fields()
    predicted["idNumber"] = "2000008"
    predicted["dateOfBirth"]["day"] = "2"
    predicted["mobilePhone"] = "502474947"
    predicted["signature"] = "present"
    scores = compare_to_expected(predicted, expected)
    missed = {item["field"] for item in scores["mismatches"]}
    assert "idNumber" in missed
    assert "mobilePhone" in missed
    assert "signature" in missed
    assert "dateOfBirth.day" not in missed
    assert scores["accuracy"] < 1
    assert scores["precision"] < 1


def test_statistics_keep_scores_and_drop_values_and_secrets(tmp_path):
    path = tmp_path / "runs.json"
    record_run(
        {
            "file_type": "pdf",
            "detected_language": "he",
            "output_language": "en",
            "completeness": 0.9714,
            "accuracy": 0.96,
            "ocr_calls": 1,
            "failures": [
                {
                    "field": "idNumber",
                    "source": "validation",
                    "reason": "id_checksum",
                    "value": "123456789",
                    "key": SECRET_DI,
                }
            ],
            "document_text": "טננהוים",
            "openai_key": SECRET_OA,
        },
        path,
    )
    saved = path.read_text(encoding="utf-8")
    assert "123456789" not in saved
    assert SECRET_DI not in saved
    assert SECRET_OA not in saved
    assert "טננהוים" not in saved
    runs = load_runs(path)
    assert runs[0]["failures"] == [{"field": "idNumber", "source": "validation", "reason": "id_checksum"}]
    body = share_body(runs)
    assert "123456789" not in body
    assert "Later versions will include a button to upload the data directly." in body
    assert mailto_link(runs).startswith("mailto:userStatisticsKPMG@gmail.com")


def test_azure_failure_is_recorded_without_the_key(caplog):
    import logging

    fields = materialize(HEBREW_COMPLETE)

    class DownChat:
        def __init__(self):
            self.calls = 0

        def complete(self, messages):
            self.calls += 1
            raise UpstreamFailure(
                "openai",
                "Azure OpenAI did not return JSON for this document.",
                details="APIConnectionError: connection reset",
            )

    chat = DownChat()
    trace = []
    with caplog.at_level(logging.ERROR, logger="phase1.services"):
        try:
            extract_document(
                _tiny_pdf(),
                "sample.pdf",
                "en",
                _credentials(),
                layout_client=ScriptedLayout(_layout(fields, 0.96)),
                chat_client=chat,
                trace=trace,
            )
        except UpstreamFailure as exc:
            assert exc.code == "connection"
            assert str(exc) == "Connection could not be established. Try again later."
            assert exc.details == ""
        else:
            raise AssertionError("the Azure failure was swallowed")
    blob = json.dumps(trace)
    assert chat.calls == 4
    assert "send the transcription to the LLM" in blob
    assert "connection reset" not in blob
    assert "kind=connection" in caplog.text
    assert "connection reset" in caplog.text
    assert SECRET_DI not in blob
    assert SECRET_OA not in blob
    assert SECRET_DI not in caplog.text
    assert SECRET_OA not in caplog.text
    assert blob.count("the LLM call failed") == 4


def test_a_dropped_connection_is_retried_and_a_refused_key_is_not(caplog):
    import logging

    from phase1.scenarios import ScriptedChat

    fields = materialize(HEBREW_COMPLETE)
    layout = _layout(fields, 0.96)

    class FlakyReader:
        def __init__(self):
            self.calls = 0

        def analyze(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls < 3:
                raise ConnectionResetError("connection reset by peer")
            return layout

    reader = FlakyReader()
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=reader,
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": fields, "evidence": {}}),
    )
    assert reader.calls == 3
    assert result.ocr_calls == 1

    class Denied(Exception):
        status_code = 401

        def __str__(self):
            return "Unauthorized. Access denied due to invalid subscription key."

    class RefusedReader:
        def __init__(self):
            self.calls = 0

        def analyze(self, *_args, **_kwargs):
            self.calls += 1
            raise Denied()

    refused = RefusedReader()
    with caplog.at_level(logging.ERROR, logger="phase1.services"):
        try:
            extract_document(
                _tiny_pdf(),
                "sample.pdf",
                "en",
                _credentials(),
                layout_client=refused,
                chat_client=ScriptedChat({"detectedLanguage": "he", "fields": fields, "evidence": {}}),
            )
        except UpstreamFailure as exc:
            assert exc.code == "connection"
            assert "Try again later" in str(exc)
        else:
            raise AssertionError("a refused key was retried until it succeeded")
    assert refused.calls == 1
    assert "kind=credentials" in caplog.text
    assert "Unauthorized" in caplog.text

    class Exhausted(Exception):
        status_code = 429

        def __str__(self):
            return "You exceeded your current quota."

    class QuotaChat:
        def __init__(self):
            self.calls = 0

        def complete(self, _messages):
            self.calls += 1
            raise Exhausted()

    quota = QuotaChat()
    with caplog.at_level(logging.ERROR, logger="phase1.services"):
        try:
            extract_document(
                _tiny_pdf(),
                "sample.pdf",
                "en",
                _credentials(),
                layout_client=ScriptedLayout(layout),
                chat_client=quota,
            )
        except UpstreamFailure as exc:
            assert str(exc) == "Connection could not be established. Try again later."
        else:
            raise AssertionError("a quota failure was ignored")
    assert quota.calls == 1
    assert "kind=quota" in caplog.text


def test_schema_rejection_is_sent_back_and_stops_at_three_calls():
    fields = materialize(HEBREW_COMPLETE)
    good = {
        "detectedLanguage": "Hebrew",
        "fields": empty_fields(),
        "evidence": {},
    }
    good["fields"]["idNumber"] = 123456782

    class RepairThenStop:
        def __init__(self):
            self.calls = []

        def complete(self, messages):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return {"detectedLanguage": "he", "fields": {"dateOfInjury": "16/04/2022"}, "evidence": {}}
            return good

    chat = RepairThenStop()
    extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_layout(fields, 0.96)),
        chat_client=chat,
    )
    assert len(chat.calls) == 2
    follow_up = chat.calls[1][-1]["content"]
    assert "Schema validation failed" in follow_up
    assert "dateOfInjury" in follow_up
    accepted = accept_reply(good)
    assert accepted["detectedLanguage"] == "he"
    assert accepted["fields"]["idNumber"] == "123456782"

    class AlwaysWrong:
        def __init__(self):
            self.calls = 0

        def complete(self, messages):
            self.calls += 1
            return {"detectedLanguage": "he", "fields": {"dateOfInjury": "16/04/2022"}, "evidence": {}}

    broken = AlwaysWrong()
    try:
        extract_document(
            _tiny_pdf(),
            "sample.pdf",
            "en",
            _credentials(),
            layout_client=ScriptedLayout(_layout(fields, 0.96)),
            chat_client=broken,
        )
    except UpstreamFailure as exc:
        assert exc.code == "schema"
        assert "dateOfInjury" in exc.details
    else:
        raise AssertionError("a bad schema was accepted")
    assert broken.calls == 3
    assert "dateOfBirth" in SYSTEM_PROMPT
    assert "evidence" in SYSTEM_PROMPT
    assert "Do not add keys" in SYSTEM_PROMPT


_HALEVI_PAGE = """
תאריך קבלת הטופס בקופה
03072001
שנה חודש יום
תאריך מילוי הטופס
14092006
שנה חודש יום
תאריך הפגיעה
12082005
שנה חודש יום
פרטי התובע
שם משפחה
שם פרטי
ת.ז.
שלמה
ס״ב
022456120
מין
☐
נקבה
☒
זכר
14101990
שנה חודש יום
חיים ויצמן
6
34
יוקנעם
4454124
טלפון קווי
097656054
טלפון נייד
6554412742
מאפיית האחים
12:00
12.08.2005
תאונה בדרך ללא רכב
☐
אחר
☐
ת. דרכים בדרך לעבודה/מהעבודה
☐
במפעל
☐
ת. דרכים בעבודה
☒
מקום התאונה:
האופים 17 בני ברק
במהלך העבודה נשרף ממגש לוהט.
הפנים במיוחד הלחי הימנית
חתימהX
למילוי ע״י המוסד הרפואי
☒
מאוחדת
☐
לאומית
☐
מכבי
☐
כללית
☐
הנפגע חבר בקופת חולים
מהות התאונה (אבחנות רפואיות):
הלוי
תאריך לידה
"""


def test_halevi_transcription_keeps_values_the_page_shows():
    reported = {
        "lastName": "הלוי",
        "firstName": "שלמה",
        "idNumber": "",
        "gender": "זכר",
        "dateOfBirth": {"day": "", "month": "", "year": ""},
        "address": {
            "street": "חיים ויצמן",
            "houseNumber": "6",
            "entrance": "",
            "apartment": "34",
            "city": "יוקנעם",
            "postalCode": "4454124",
            "poBox": "",
        },
        "landlinePhone": "",
        "mobilePhone": "",
        "jobType": "מאפיית האחים",
        "dateOfInjury": {"day": "12", "month": "08", "year": "2005"},
        "timeOfInjury": "12:00",
        "accidentLocation": "במפעל",
        "accidentAddress": "האופים 17 בני ברק",
        "accidentDescription": "במהלך העבודה נשרף ממגש לוהט.",
        "injuredBodyPart": "הפנים במיוחד הלחי הימנית",
        "signature": "present",
        "formFillingDate": {"day": "", "month": "", "year": ""},
        "formReceiptDateAtClinic": {"day": "", "month": "", "year": ""},
        "medicalInstitutionFields": {
            "healthFundMember": "כללית",
            "natureOfAccident": "ת. דרכים בעבודה",
            "medicalDiagnoses": "",
        },
    }
    words = []
    for index, token in enumerate(_HALEVI_PAGE.split()):
        if token.startswith("<!--") or token in {"☐", "☒"}:
            continue
        words.append(OcrWord(token, 0.99, 1, 10, float(index)))
    layout = LayoutDocument(
        markdown=_HALEVI_PAGE,
        words=words,
        selection_marks=[SelectionMark("selected", 0.97, "חתימה", 1)],
        languages=["he"],
    )
    result = extract_document(
        _tiny_pdf(),
        "halevi.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(layout),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    found = result.canonical_fields
    assert get_path(found, "idNumber") == "022456120"
    assert get_path(found, "dateOfBirth.day") == "14"
    assert get_path(found, "dateOfBirth.month") == "10"
    assert get_path(found, "dateOfBirth.year") == "1990"
    assert get_path(found, "landlinePhone") == "097656054"
    assert get_path(found, "mobilePhone") == "6554412742"
    assert get_path(found, "formFillingDate.day") == "14"
    assert get_path(found, "formFillingDate.month") == "09"
    assert get_path(found, "formFillingDate.year") == "2006"
    assert get_path(found, "formReceiptDateAtClinic.day") == "03"
    assert get_path(found, "formReceiptDateAtClinic.month") == "07"
    assert get_path(found, "formReceiptDateAtClinic.year") == "2001"
    assert get_path(found, "accidentLocation") == "מאפיית האחים"
    assert get_path(found, "medicalInstitutionFields.healthFundMember") == "מאוחדת"
    assert get_path(found, "medicalInstitutionFields.natureOfAccident") == ""
    assert get_path(found, "dateOfInjury.day") == "12"
    assert any(item["field"] == "idNumber" and item["reason"] == "id_checksum" for item in result.failures)


def test_example_one_keeps_the_ten_digit_id_and_splits_the_phones():
    page = """
ת.ז.
8 7 7 5 2 4 5 6 3 1
מין
☒
זכר
טלפון קווי
0
טלפון נייד
0 5 0 2 4 7 4 9 4 7
סוג העבודה
מלצרות
"""
    words = [
        OcrWord("8775245631", 0.99, 1, 10, 1),
        OcrWord("0502474947", 0.99, 1, 10, 2),
        OcrWord("זכר", 0.99, 1, 10, 3),
        OcrWord("מלצרות", 0.99, 1, 10, 4),
        *[OcrWord(token, 0.99, 1, 10, 10 + index) for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב".split())],
    ]
    reported = empty_fields()
    reported["idNumber"] = "8775245631"
    reported["landlinePhone"] = "6502474947"
    reported["mobilePhone"] = "6502474947"
    reported["gender"] = "זכר"
    layout = LayoutDocument(
        markdown=page,
        words=words,
        selection_marks=[SelectionMark("selected", 0.99, "זכר", 1)],
        languages=["he"],
    )
    result = extract_document(
        _tiny_pdf(),
        "283_ex1.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(layout),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "idNumber") == "8775245631"
    assert get_path(result.canonical_fields, "landlinePhone") == ""
    assert get_path(result.canonical_fields, "mobilePhone") == "0502474947"
    assert result.irregular == [{"field": "idNumber", "value": "8775245631", "reason": "id_ten_digits"}]
    assert any(item["field"] == "idNumber" and item["reason"] == "id_ten_digits" for item in result.failures)


def test_a_shortened_ten_digit_id_is_restored_and_not_sent_back():
    reported = empty_fields()
    reported["idNumber"] = "123456782"
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    chat = ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}})
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="ת.ז.\n1234567821\nמין\n",
                words=[OcrWord("1234567821", 0.99, 1, 2, 2), *fillers],
                languages=["he"],
            )
        ),
        chat_client=chat,
    )
    assert get_path(result.canonical_fields, "idNumber") == "1234567821"
    assert result.irregular == [{"field": "idNumber", "value": "1234567821", "reason": "id_ten_digits"}]
    assert len(chat.calls) == 1


def test_the_membership_checkbox_is_not_a_health_fund():
    def at(text, x0, x1, y):
        y = y / 72
        return OcrWord(text, 0.99, 1, (x0 + x1) / 144, y, x0=x0 / 72, y0=y - 0.08, x1=x1 / 72, y1=y + 0.08)

    labels = [
        at("הנפגע", 495.4, 519.5, 708.2),
        at("חבר", 476.2, 492.6, 708.2),
        at("בקופת", 448.4, 473.4, 708.2),
        at("חולים", 424.3, 445.6, 708.2),
        at("כללית", 382.0, 404.5, 708.2),
        at("מאוחדת", 328.4, 359.8, 708.2),
    ]
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב".split())
    ]
    reported = empty_fields()
    reported["medicalInstitutionFields"]["healthFundMember"] = "כללית"
    member = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="☒\nכללית\n",
                words=[*labels, *fillers],
                selection_marks=[
                    SelectionMark("selected", 0.95, "חבר", 1, x=(523.7 + 6) / 72, y=(699.1 + 6) / 72),
                    SelectionMark("unselected", 0.95, "כללית", 1, x=(408.5 + 6) / 72, y=(699.1 + 6) / 72),
                ],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(member.canonical_fields, "medicalInstitutionFields.healthFundMember") == ""

    fund = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="☐\nהנפגע חבר בקופת חולים\n☒\nמאוחדת\n",
                words=[*labels, *fillers],
                selection_marks=[
                    SelectionMark("unselected", 0.95, "חבר", 1, x=(523.7 + 6) / 72, y=(699.1 + 6) / 72),
                    SelectionMark("selected", 0.95, "כללית", 1, x=(408.5 + 6) / 72, y=(699.1 + 6) / 72),
                ],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(fund.canonical_fields, "medicalInstitutionFields.healthFundMember") == "כללית"


def test_a_bad_mobile_prefix_stays_in_the_json_and_is_not_sent_back_to_ocr():
    reported = empty_fields()
    reported["mobilePhone"] = "6502474947"
    word = OcrWord("6502474947", 0.99, 1, 1.6, 2.15, x0=1.0, y0=2.0, x1=2.2, y1=2.3)
    fillers = [OcrWord(token, 0.99, 1, 1, index) for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())]
    layout = LayoutDocument(
        markdown="טלפון נייד\n6502474947\n",
        words=[word, *fillers],
        languages=["he"],
        pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
    )
    client = ScriptedLayout(layout)
    chat = ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}})
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=client,
        chat_client=chat,
    )
    assert get_path(result.canonical_fields, "mobilePhone") == "6502474947"
    assert result.ocr_calls == 1
    assert [call["scope"] for call in client.calls] == ["page"]
    assert result.irregular == [{"field": "mobilePhone", "value": "6502474947", "reason": "phone_prefix"}]
    assert len(chat.calls) == 3


def test_a_missing_similar_or_extra_field_name_does_not_drop_the_document():
    accepted = accept_reply(
        {
            "detectedLanguage": "he",
            "fields": {
                "last_name": "הלוי",
                "surname": "לא בשימוש",
                "firstName": "שלמה",
                "שם המשפחה": "מיותר",
                "reviewer": "should not become a field",
                "dateOfBirth": {"Day": "14", "month": "10", "year": "1990"},
            },
            "evidence": {},
        }
    )
    assert accepted["fields"]["lastName"] == "הלוי"
    assert accepted["fields"]["firstName"] == "שלמה"
    assert accepted["fields"]["idNumber"] == ""
    assert accepted["fields"]["dateOfBirth"] == {"day": "14", "month": "10", "year": "1990"}
    assert "reviewer" not in accepted["fields"]
    actions = {(note["path"], note["action"]) for note in accepted["schemaNotes"]}
    assert ("surname", "dropped") in actions or ("surname", "renamed") in actions
    assert ("reviewer", "dropped") in actions
    assert accepted["fields"]["lastName"] != "לא בשימוש"


class _SequenceChat:
    def __init__(self, payloads: list[dict]):
        self.payloads = payloads
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> dict:
        self.calls.append(messages)
        return self.payloads[min(len(self.calls) - 1, len(self.payloads) - 1)]


def _phone_layout(*numbers: str) -> LayoutDocument:
    fillers = [OcrWord(token, 0.99, 1, 1, index) for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())]
    words = [OcrWord(number, 0.99, 1, 1, 20 + index) for index, number in enumerate(numbers)]
    return LayoutDocument(
        markdown="\n".join(numbers),
        words=[*words, *fillers],
        languages=["he"],
    )


def test_the_same_illegal_phone_is_shown_and_listed():
    reported = empty_fields()
    reported["mobilePhone"] = "6502474947"
    chat = ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}})
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_phone_layout("6502474947")),
        chat_client=chat,
    )
    assert get_path(result.canonical_fields, "mobilePhone") == "6502474947"
    assert result.irregular == [{"field": "mobilePhone", "value": "6502474947", "reason": "phone_prefix"}]
    assert len(chat.calls) == 3
    assert "capped 0" in chat.calls[1][-1]["content"]
    assert "does not start with 0" in chat.calls[2][-1]["content"]
    assert get_path(result.model_json, "mobilePhone") == "6502474947"


def test_a_confident_first_digit_replaces_only_that_digit_and_the_phone_is_checked_again():
    first = empty_fields()
    first["mobilePhone"] = "6502474947"
    sure = _SequenceChat(
        [
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
            {"phones": {"mobilePhone": {"digit": "0", "confidence": 91}}},
        ]
    )
    replaced = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_phone_layout("6502474947")),
        chat_client=sure,
    )
    assert get_path(replaced.canonical_fields, "mobilePhone") == "0502474947"
    assert replaced.irregular == []
    assert all(item["field"] != "mobilePhone" for item in replaced.failures)
    assert get_path(replaced.model_json, "mobilePhone") == "6502474947"
    assert replaced.ocr_calls == 1
    assert replaced.accuracy == 1
    assert replaced.completeness == 1
    assert replaced.grade_notes == [
        {"kind": "authorized", "field": "mobilePhone", "from_digit": "6", "to_digit": "0"}
    ]

    unsure = _SequenceChat(
        [
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
            {"phones": {"mobilePhone": {"digit": "0", "confidence": 80}}},
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
        ]
    )
    kept = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_phone_layout("6502474947")),
        chat_client=unsure,
    )
    assert get_path(kept.canonical_fields, "mobilePhone") == "6502474947"
    assert kept.irregular == [{"field": "mobilePhone", "value": "6502474947", "reason": "phone_prefix"}]


def test_a_correction_is_used_only_when_the_transcription_contains_it():
    first = empty_fields()
    first["mobilePhone"] = "6502474947"
    invented = empty_fields()
    invented["mobilePhone"] = "0502474947"
    chat = _SequenceChat(
        [
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
            {"detectedLanguage": "he", "fields": invented, "evidence": {}},
        ]
    )
    kept = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_phone_layout("6502474947")),
        chat_client=chat,
    )
    assert get_path(kept.canonical_fields, "mobilePhone") == "6502474947"
    assert kept.irregular[0]["field"] == "mobilePhone"

    grounded = empty_fields()
    grounded["mobilePhone"] = "0502474947"
    adopted_chat = _SequenceChat(
        [
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
            {"detectedLanguage": "he", "fields": grounded, "evidence": {}},
        ]
    )
    adopted = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_phone_layout("6502474947", "0502474947")),
        chat_client=adopted_chat,
    )
    assert get_path(adopted.canonical_fields, "mobilePhone") == "0502474947"
    assert adopted.irregular == []
    assert all(item["field"] != "mobilePhone" for item in adopted.failures)
    assert get_path(adopted.model_json, "mobilePhone") == "6502474947"


def _glyphs(text: str, x0: float = 1.0, y0: float = 2.0, gap: float = 0.03) -> list[OcrWord]:
    words = []
    x = x0
    width = 0.12
    height = 0.18
    for char in text:
        if char == " ":
            x += width * 2
            continue
        words.append(
            OcrWord(char, 0.96, 1, x + width / 2, y0 + height / 2, x0=x, y0=y0, x1=x + width, y1=y0 + height)
        )
        x += width + gap
    return words


def _glyph_page(*runs: list[OcrWord]) -> LayoutDocument:
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    words = [word for run in runs for word in run]
    return LayoutDocument(markdown=" ".join(word.text for word in words), words=[*words, *fillers], languages=["he"])


def test_a_checkbox_off_the_signature_line_is_not_a_signature():
    reported = empty_fields()
    reported["signature"] = "present"
    tokens = "שם משפחה שם פרטי כתובת רחוב מין זכר חתימה".split()
    fillers = []
    for index, token in enumerate(tokens):
        y0 = 1.0 + index * 0.3
        fillers.append(OcrWord(token, 0.99, 1, 1.1, y0 + 0.08, x0=0.8, y0=y0, x1=1.4, y1=y0 + 0.16))
    # Each filler is on its own row, so the name labels are not paired.
    # The only selected mark is the gender box.
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="זכר\n",
                words=fillers,
                selection_marks=[SelectionMark("selected", 0.95, "זכר", 1, x=7.08, y=3.97)],
                languages=["he"],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "signature") == ""

    unmarked = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="חתימה\n",
                words=[OcrWord(token, 0.99, 1, 1, index) for index, token in enumerate(tokens)],
                selection_marks=[SelectionMark("selected", 0.97, "חתימה", 1)],
                languages=["he"],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(unmarked.canonical_fields, "signature") == ""
    assert any(
        item["field"] == "signature" and item["reason"] == "no_handwriting_on_the_line"
        for item in unmarked.failures
    )


def test_progress_steps_are_reported_while_the_document_is_read():
    seen = []
    extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="שם",
                words=[OcrWord("שם", 0.9, 1, 1, index) for index in range(8)],
                languages=["he"],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
        on_step=seen.append,
    )
    labels = [item["step"] for item in seen]
    assert "send the file to Document Intelligence (OCR)" in labels
    assert "publish the JSON" in labels


def test_handwriting_on_the_line_is_a_signature_and_the_printed_x_is_not():
    fillers = [
        OcrWord("שם", 0.99, 1, 1.0, 1.0, x0=0.8, y0=0.9, x1=1.2, y1=1.1),
        *[
            OcrWord(token, 0.99, 1, 1.0, 1.2 + index * 0.2, x0=0.8, y0=1.1, x1=1.4, y1=1.3)
            for index, token in enumerate("משפחה שם פרטי כתובת רחוב מין זכר".split())
        ],
    ]
    signed = empty_fields()
    name = OcrWord("משה", 0.96, 1, 1.4, 9.05, x0=1.0, y0=8.9, x1=1.8, y1=9.2)
    present = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(markdown="משה\nחתימה\n", words=[name, *fillers], languages=["he"])
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": signed, "evidence": {}}),
    )
    assert get_path(present.canonical_fields, "signature") == "present"

    only_x = empty_fields()
    only_x["signature"] = "present"
    marked = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="חתימה\n",
                words=fillers,
                selection_marks=[SelectionMark("selected", 0.9, "חתימה", 1, x=2.7, y=9.05)],
                languages=["he"],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": only_x, "evidence": {}}),
    )
    assert get_path(marked.canonical_fields, "signature") == ""


def test_the_accident_sentence_is_copied_from_its_label():
    sentence = "החלקתי על רצפה רטובה"
    page = f"תאור התאונה\n{sentence}\nהאיבר שנפגע\nשם משפחה שם פרטי כתובת רחוב\n"
    words = [OcrWord(sentence, 0.99, 1, 1, 1), *[OcrWord(token, 0.99, 1, 1, index) for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין".split())]]
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(LayoutDocument(markdown=page, words=words, languages=["he"])),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "accidentDescription") == sentence


def test_a_low_confidence_page_asks_for_a_clearer_image_even_when_the_json_is_blank():
    words = [
        OcrWord(token, 0.30, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    faint = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(LayoutDocument(markdown="שם", words=words, languages=["he"])),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert faint.completeness == 1
    assert CLEAR_IMAGE["en"] in faint.display_advice("en")
    clear = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    blank = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(LayoutDocument(markdown="שם", words=clear, languages=["he"])),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert blank.display_advice("en") == []


def test_letters_in_section_five_boxes_are_read_as_the_two_words():
    nature = _glyphs("הליפנ", x0=5.0, y0=10.4)
    diagnosis = _glyphs("ךתח", x0=3.0, y0=10.4)
    assert match_confidence(_glyph_page(nature), "נפילה") is not None
    assert match_confidence(_glyph_page(diagnosis), "חתך") is not None
    assert match_confidence(_glyph_page(_glyphs("Fall", x0=5.2, y0=10.4)), "Fall") is not None
    apart = _glyphs("נפ") + _glyphs("ילה", x0=6.0)
    assert match_confidence(_glyph_page(apart), "נפילה") is None
    reported = empty_fields()
    fillers = [OcrWord(token, 0.99, 1, 1, index) for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())]
    label = OcrWord("מהות", 0.99, 1, 4.7, 10.5, x0=4.4, y0=10.35, x1=5.0, y1=10.6)
    footer = [
        OcrWord("טופס", 0.99, 1, 6.4, 11.3, x0=6.0, y0=11.2, x1=6.8, y1=11.4),
        OcrWord("זה", 0.99, 1, 5.5, 11.3, x0=5.3, y0=11.2, x1=5.7, y1=11.4),
        OcrWord("מנוסח", 0.99, 1, 4.4, 11.3, x0=3.8, y0=11.2, x1=5.0, y1=11.4),
    ]
    layout = LayoutDocument(
        markdown="מהות התאונה\nאבחנות רפואיות\nזה\n",
        words=[*nature, *diagnosis, label, *footer, *fillers],
        languages=["he"],
        pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
    )
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(layout),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "medicalInstitutionFields.natureOfAccident") == "נפילה"
    assert get_path(result.canonical_fields, "medicalInstitutionFields.medicalDiagnoses") == "חתך"
    spaced_nature = OcrWord(
        "נ פ י ל ה", 0.97, 1, 5.6, 10.5, x0=5.1, y0=10.4, x1=6.2, y1=10.6
    )
    spaced_diagnosis = OcrWord(
        "ח ת ך", 0.97, 1, 3.4, 10.5, x0=3.0, y0=10.4, x1=3.8, y1=10.6
    )
    spaced = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות התאונה (אבחנות רפואיות):\nנ פ י ל ה  ח ת ך\n",
                words=[spaced_nature, spaced_diagnosis, label, *footer, *fillers],
                languages=["he"],
                pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert get_path(spaced.canonical_fields, "medicalInstitutionFields.natureOfAccident") == "נפילה"
    assert get_path(spaced.canonical_fields, "medicalInstitutionFields.medicalDiagnoses") == "חתך"
    empty_line = empty_fields()
    empty_line["medicalInstitutionFields"]["natureOfAccident"] = "זה"
    blank = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות התאונה\nטופס זה מנוסח\n",
                words=[label, *footer, *fillers],
                languages=["he"],
                pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_line, "evidence": {}}),
    )
    assert get_path(blank.canonical_fields, "medicalInstitutionFields.natureOfAccident") == ""
    on_the_line = OcrWord("זה", 0.99, 1, 5.5, 10.5, x0=5.2, y0=10.4, x1=5.8, y1=10.6)
    written_there = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות התאונה\nזה\nטופס זה מנוסח\n",
                words=[on_the_line, label, *footer, *fillers],
                languages=["he"],
                pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert get_path(written_there.canonical_fields, "medicalInstitutionFields.natureOfAccident") == "זה"


def test_the_printed_affidavit_does_not_fill_the_doctor_boxes():
    affidavit = ["ידוע", "לי", "שמסירת", "פרטים", "לא", "נכונים", "או", "העלמת", "נתונים"]
    words = []
    x = 1.2
    for token in affidavit:
        words.append(OcrWord(token, 0.95, 1, x + 0.2, 10.5, x0=x, y0=10.35, x1=x + 0.4, y1=10.6))
        x += 0.55
    label = OcrWord("מהות", 0.99, 1, 7.2, 10.5, x0=6.9, y0=10.35, x1=7.5, y1=10.6)
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    reported = empty_fields()
    reported["medicalInstitutionFields"]["natureOfAccident"] = "".join(affidavit)
    reported["medicalInstitutionFields"]["medicalDiagnoses"] = "7719"
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות התאונה\n" + " ".join(affidavit) + "\n7719\n",
                words=[*words, label, *fillers],
                languages=["he"],
                pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "medicalInstitutionFields.natureOfAccident") == ""
    assert get_path(result.canonical_fields, "medicalInstitutionFields.medicalDiagnoses") == ""


def test_english_words_in_the_boxes_stay_when_the_affidavit_is_on_another_line():
    nature = _glyphs("Fall", x0=5.0, y0=10.4)
    diagnosis = _glyphs("Laceration", x0=3.0, y0=10.4)
    misread = OcrWord("7719", 0.90, 1, 4.6, 10.5, x0=4.4, y0=10.35, x1=4.9, y1=10.6)
    label = OcrWord("מהות", 0.99, 1, 6.6, 10.5, x0=6.2, y0=10.35, x1=7.0, y1=10.6)
    affidavit = []
    x = 1.2
    for token in ("ידוע", "לי", "שמסירת", "פרטים", "נכונים"):
        affidavit.append(OcrWord(token, 0.95, 1, x + 0.2, 8.5, x0=x, y0=8.4, x1=x + 0.4, y1=8.6))
        x += 0.55
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    reported = empty_fields()
    reported["medicalInstitutionFields"]["natureOfAccident"] = "ידועלישמסירתפרטיםנכונים"
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="מהות התאונה\nFall\nLaceration\n7719\nידוע לי שמסירת פרטים נכונים\n",
                words=[*nature, *diagnosis, misread, label, *affidavit, *fillers],
                languages=["en", "he"],
                pages=[{"number": 1, "width": 8.27, "height": 11.69, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "en", "fields": reported, "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "medicalInstitutionFields.natureOfAccident") == "Fall"
    assert get_path(result.canonical_fields, "medicalInstitutionFields.medicalDiagnoses") == "Laceration"


def test_two_selected_checkboxes_are_cleared_and_one_is_kept():
    both = """
מין
☒
זכר
☒
נקבה
מקום התאונה:
☒
במפעל
☒
אחר
שם משפחה שם פרטי כתובת רחוב
"""
    reported = empty_fields()
    reported["gender"] = "זכר"
    reported["accidentLocation"] = "במפעל"
    cleared = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_marked_page(both)),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(cleared.canonical_fields, "gender") == ""
    assert get_path(cleared.canonical_fields, "accidentLocation") == ""

    one = """
מין
☐
נקבה
☒
זכר
שם משפחה שם פרטי כתובת רחוב מין
"""
    kept = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_marked_page(one)),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert get_path(kept.canonical_fields, "gender") == "זכר"


def test_an_empty_injury_date_does_not_borrow_another_date():
    page = """
תאריך הפגיעה
שעת הפגיעה
תאריך לידה
02021995
שנה חודש יום
שם משפחה שם פרטי כתובת
"""
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(_marked_page(page)),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": empty_fields(), "evidence": {}}),
    )
    assert get_path(result.canonical_fields, "dateOfInjury.day") == ""
    assert get_path(result.canonical_fields, "dateOfBirth.day") == "02"
    assert get_path(result.canonical_fields, "dateOfBirth.year") == "1995"


def test_a_checkbox_is_paired_with_the_label_on_its_left():
    def word(text, x0, x1, y0, y1):
        return OcrWord(text, 0.99, 1, (x0 + x1) / 2, (y0 + y1) / 2, x0=x0, y0=y0, x1=x1, y1=y1)

    labels = [
        word("במפעל", 6.32, 6.65, 6.40, 6.55),
        word("ת", 5.93, 6.01, 6.40, 6.55),
        word("דרכים", 5.54, 5.86, 6.40, 6.55),
        word("בעבודה", 5.14, 5.51, 6.40, 6.55),
        word("כללית", 5.30, 5.62, 9.80, 9.95),
        word("מאוחדת", 4.56, 5.00, 9.80, 9.95),
        word("זכר", 6.75, 6.94, 3.90, 4.05),
        word("נקבה", 5.96, 6.25, 3.90, 4.05),
        word("זכר", 4.52, 4.73, 10.75, 10.90),
    ]
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב".split())
    ]
    reported = empty_fields()
    reported["accidentLocation"] = "ת. דרכים בעבודה"
    reported["medicalInstitutionFields"]["healthFundMember"] = "מאוחדת"
    reported["gender"] = "זכר"
    paired = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="☒\nת. דרכים בעבודה\n☒\nמאוחדת\n",
                words=[*labels, *fillers],
                selection_marks=[
                    SelectionMark("selected", 0.95, "בעבודה", 1, x=6.78, y=6.47),
                    SelectionMark("unselected", 0.95, "במפעל", 1, x=6.15, y=6.47),
                    SelectionMark("selected", 0.95, "מאוחדת", 1, x=5.76, y=9.88),
                    SelectionMark("selected", 0.95, "זכר", 1, x=7.08, y=3.97),
                    SelectionMark("unselected", 0.95, "נקבה", 1, x=6.40, y=3.97),
                ],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(paired.canonical_fields, "accidentLocation") == ""
    assert get_path(paired.canonical_fields, "medicalInstitutionFields.healthFundMember") == "כללית"
    assert get_path(paired.canonical_fields, "gender") == "זכר"

    both = empty_fields()
    both["gender"] = "זכר"
    cleared = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="☒\nזכר\n☒\nנקבה\n",
                words=[*labels, *fillers],
                selection_marks=[
                    SelectionMark("selected", 0.95, "זכר", 1, x=7.08, y=3.97),
                    SelectionMark("selected", 0.95, "נקבה", 1, x=6.40, y=3.97),
                ],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": both, "evidence": {}}),
    )
    assert get_path(cleared.canonical_fields, "gender") == ""

    guessed = empty_fields()
    guessed["accidentLocation"] = "במפעל"
    blank_row = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="☐\nבמפעל\n",
                words=[*labels, *fillers],
                selection_marks=[SelectionMark("unselected", 0.95, "במפעל", 1, x=6.78, y=6.47)],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": guessed, "evidence": {}}),
    )
    assert get_path(blank_row.canonical_fields, "accidentLocation") == ""


def test_accident_location_is_the_text_above_the_checkboxes():
    def word(text, x0, x1, y0, y1):
        return OcrWord(text, 0.99, 1, (x0 + x1) / 2, (y0 + y1) / 2, x0=x0, y0=y0, x1=x1, y1=y1)

    reported = empty_fields()
    reported["accidentLocation"] = "במפעל"
    reported["jobType"] = ""
    found = extract_document(
        _tiny_pdf(),
        "283_ex2.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(
            LayoutDocument(
                markdown="כאשר עבדתי ב\nמאפיית האחים\nמקום התאונה:\n☒\nבמפעל\n",
                words=[
                    word("כאשר", 4.05, 4.36, 5.95, 6.10),
                    word("עבדתי", 3.68, 4.02, 5.95, 6.10),
                    word("ב", 3.56, 3.64, 5.95, 6.10),
                    word("מאפיית", 1.35, 1.83, 5.90, 6.08),
                    word("האחים", 0.87, 1.31, 5.90, 6.08),
                    word("מקום", 7.00, 7.28, 6.38, 6.52),
                    word("התאונה", 6.55, 6.95, 6.38, 6.52),
                    word("במפעל", 6.32, 6.65, 6.40, 6.55),
                ],
                selection_marks=[SelectionMark("selected", 0.95, "במפעל", 1, x=6.78, y=6.47)],
                languages=["he"],
                pages=[{"number": 1, "width": 8.5, "height": 11.0, "unit": "inch"}],
            )
        ),
        chat_client=ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}}),
    )
    assert get_path(found.canonical_fields, "accidentLocation") == "מאפיית האחים"


def _marked_page(markdown: str) -> LayoutDocument:
    words = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate(markdown.split())
        if token not in {"☒", "☐"}
    ]
    return LayoutDocument(markdown=markdown, words=words, languages=["he"])


def test_spaced_digits_and_one_barred_digit_count_as_the_number():
    spaced = _glyph_page(_glyphs("1234 56782"))
    assert match_confidence(spaced, "123456782") is not None
    barred = _glyphs("123456782")
    four = next(word for word in barred if word.text == "4")
    barred.append(
        OcrWord("9", 0.94, 1, four.x, four.y0 - 0.2, x0=four.x0, y0=four.y0 - 0.2, x1=four.x1, y1=four.y0 - 0.02)
    )
    assert match_confidence(_glyph_page(barred), "123956782") is not None
    distant = _glyphs("12345678") + _glyphs("2", x0=6.0)
    assert match_confidence(_glyph_page(distant), "123456782") is None
    two_extras = _glyph_page(_glyphs("19234567802"))
    assert match_confidence(two_extras, "123456782") is None


def test_a_number_missing_from_ocr_stays_in_the_json_and_is_reviewed():
    reported = empty_fields()
    reported["idNumber"] = "123456789"
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    layout = LayoutDocument(markdown="שם משפחה הלוי", words=fillers, languages=["he"])
    chat = ScriptedChat({"detectedLanguage": "he", "fields": reported, "evidence": {}})
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(layout),
        chat_client=chat,
    )
    assert get_path(result.canonical_fields, "idNumber") == "123456789"
    assert result.irregular == [{"field": "idNumber", "value": "123456789", "reason": "not_in_ocr"}]
    assert len(chat.calls) == 2
    assert "not parsed by OCR" in chat.calls[1][-1]["content"]
    assert result.ocr_calls == 1


def test_the_review_can_replace_a_number_when_the_transcription_has_it():
    first = empty_fields()
    first["idNumber"] = "123456789"
    corrected = empty_fields()
    corrected["idNumber"] = "123456782"
    chat = _SequenceChat(
        [
            {"detectedLanguage": "he", "fields": first, "evidence": {}},
            {"detectedLanguage": "he", "fields": corrected, "evidence": {}},
        ]
    )
    words = [
        OcrWord("123456782", 0.99, 1, 2, 2),
        *[
            OcrWord(token, 0.99, 1, 1, index)
            for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
        ],
    ]
    layout = LayoutDocument(markdown="123456782", words=words, languages=["he"])
    result = extract_document(
        _tiny_pdf(),
        "sample.pdf",
        "en",
        _credentials(),
        layout_client=ScriptedLayout(layout),
        chat_client=chat,
    )
    assert get_path(result.canonical_fields, "idNumber") == "123456782"
    assert result.irregular == []


def test_a_later_manual_save_does_not_replace_the_model_json():
    from phase1.manual_edit import begin_edit, save_edit

    record = begin_edit({"mobilePhone": "6502474947"}, {"mobilePhone": "6502474947"})
    save_edit(record, {"mobilePhone": "0502474947"})
    save_edit(record, {"mobilePhone": "035551212"})
    assert record["model_json"] == {"mobilePhone": "6502474947"}
    assert record["published_json"] == {"mobilePhone": "6502474947"}
    assert record["last_saved"] == {"mobilePhone": "035551212"}


def _graded_page(*extra: OcrWord) -> LayoutDocument:
    fillers = [
        OcrWord(token, 0.99, 1, 1, index)
        for index, token in enumerate("שם משפחה שם פרטי כתובת רחוב מין זכר".split())
    ]
    return LayoutDocument(markdown="שם", words=[*extra, *fillers], languages=["he"])


def test_accuracy_and_completeness_follow_handwriting_words():
    from phase1.grounding import drop_low_confidence_numbers
    from phase1.scoring import grade_handwriting

    name = OcrWord("הלוי", 0.91, 1, 1, 1)
    placed = empty_fields()
    placed["lastName"] = "הלוי"
    clear = grade_handwriting(_graded_page(name), placed)
    assert clear.accuracy == 1
    assert clear.completeness == 1
    assert clear.filled_fields == 1
    assert clear.notes == []

    missed = grade_handwriting(_graded_page(name), empty_fields())
    assert missed.accuracy == 0
    assert missed.completeness == 0
    assert missed.notes[0]["kind"] == "unused_clear"
    assert missed.notes[0]["text"] == "הלוי"

    faint_name = OcrWord("הלוי", 0.54, 1, 1, 1)
    used_faint = grade_handwriting(_graded_page(faint_name), placed)
    assert used_faint.accuracy == 0
    assert used_faint.completeness == 1
    assert used_faint.notes[0]["kind"] == "used_low"

    left_out = grade_handwriting(_graded_page(faint_name), empty_fields())
    assert left_out.accuracy == 1
    assert left_out.completeness == 1
    assert left_out.notes == []

    both = grade_handwriting(_graded_page(name, OcrWord("שלמה", 0.95, 1, 2, 2)), placed)
    assert both.accuracy == 0.5
    assert both.completeness == 0.5

    blank = grade_handwriting(_graded_page(), empty_fields())
    assert blank.accuracy == 1
    assert blank.completeness == 1
    assert blank.filled_fields == 0

    unreadable = grade_handwriting(LayoutDocument(markdown="", words=[], languages=[]), empty_fields())
    assert unreadable.accuracy == 0
    assert unreadable.completeness == 0

    at_the_line = OcrWord("הלוי", 0.60, 1, 1, 1)
    assert grade_handwriting(_graded_page(at_the_line), placed).notes == []


def test_a_doctor_line_digit_and_a_dropped_faint_digit_are_graded_apart():
    from phase1.grounding import drop_low_confidence_numbers
    from phase1.scoring import grade_handwriting

    label = OcrWord("מהות", 0.99, 1, 4.7, 10.5, x0=4.4, y0=10.35, x1=5.0, y1=10.6)
    digit = OcrWord("7719", 0.80, 1, 5.2, 10.5, x0=5.1, y0=10.35, x1=5.6, y1=10.6)
    page = _graded_page(label, digit)
    drop_low_confidence_numbers(page)
    ignored = grade_handwriting(page, empty_fields())
    assert ignored.accuracy == 1
    assert ignored.completeness == 1
    assert ignored.notes == []
    assert layout_has_no_token(page, "7719")

    faint = OcrWord("123456782", 0.40, 1, 3, 3)
    faint_page = _graded_page(faint)
    drop_low_confidence_numbers(faint_page)
    unused = grade_handwriting(faint_page, empty_fields())
    assert unused.accuracy == 1
    assert unused.completeness == 1
    assert unused.notes == []
    published = empty_fields()
    published["idNumber"] = "123456782"
    copied = grade_handwriting(faint_page, published)
    assert copied.accuracy == 0
    assert copied.completeness == 1
    assert copied.notes[0]["kind"] == "used_low"
    assert copied.notes[0]["field"] == "idNumber"


def test_a_printed_label_with_its_x_is_not_a_miss_and_a_repeated_word_is_one_line():
    from phase1.form_text import is_form_text
    from phase1.scoring import grade_handwriting

    assert is_form_text("חתימהx")
    assert is_form_text("חתימהX")
    assert is_form_text("חתימה\uf0fb")
    assert is_form_text("קופ״ח/ביה״ח")
    assert is_form_text("קופ״ח")
    assert is_form_text("ביה״ח")
    assert not is_form_text("הלוי")
    glued = grade_handwriting(
        _graded_page(OcrWord("חתימהx", 0.97, 1, 2, 3), OcrWord("חתימהX", 0.9, 1, 2.05, 3.05)),
        empty_fields(),
    )
    assert glued.notes == []
    assert glued.accuracy == 1
    assert glued.completeness == 1

    first = OcrWord("הלוי", 0.91, 1, 2, 3, x0=1.8, y0=2.8, x1=2.4, y1=3.1)
    second = OcrWord("הלוי", 0.88, 1, 2.02, 3.02, x0=1.82, y0=2.82, x1=2.42, y1=3.12)
    placed = empty_fields()
    placed["firstName"] = "שלמה"
    repeated = grade_handwriting(
        _graded_page(first, second, OcrWord("שלמה", 0.95, 1, 4, 4, x0=3.6, y0=3.8, x1=4.4, y1=4.2)),
        placed,
    )
    assert [note["text"] for note in repeated.notes] == ["הלוי"]
    assert repeated.accuracy == 0.5
    assert repeated.completeness == 0.5


def test_an_authorized_phone_digit_is_listed_and_left_out_of_both_grades():
    from phase1.scoring import grade_handwriting

    original = OcrWord("6502474947", 0.9, 1, 1, 1)
    synthetic = OcrWord("0502474947", 0.9, 1, 1, 2, synthetic=True)
    fields = empty_fields()
    fields["mobilePhone"] = "0502474947"
    granted = grade_handwriting(
        _graded_page(original, synthetic),
        fields,
        [{"field": "mobilePhone", "action": "replaced", "ocr_value": "6502474947", "digit": "0"}],
    )
    assert granted.accuracy == 1
    assert granted.completeness == 1
    assert granted.notes == [
        {"kind": "authorized", "field": "mobilePhone", "from_digit": "6", "to_digit": "0"}
    ]
    withheld = grade_handwriting(_graded_page(original, synthetic), fields, [])
    assert withheld.accuracy == 0
    assert withheld.notes[0]["kind"] == "unused_clear"


def layout_has_no_token(layout: LayoutDocument, token: str) -> bool:
    return all(word.text != token for word in [*layout.words, *layout.dropped_digits])


def test_the_page_shows_the_filled_count_and_the_grade_lines():
    from streamlit.testing.v1 import AppTest

    from phase1.pipeline import ExtractionResult

    app = AppTest.from_file("phase1/app.py", default_timeout=30)
    app.session_state["result"] = ExtractionResult(
        canonical_fields={"lastName": "הלוי"},
        detected_language="he",
        completeness=0.5,
        accuracy=0.5,
        filled_fields=1,
        grade_notes=[{"kind": "unused_clear", "text": "הלוי", "confidence": 0.91, "field": ""}],
    )
    app.run()
    captions = [item.value for item in app.caption]
    assert any("1 of 35 fields filled" in value for value in captions)
    assert any("Handwriting is an OCR word" in value for value in captions)
    shown = " ".join(item.value for item in list(app.markdown) + list(app.text))
    assert "הלוי" in shown
    assert "91% OCR confidence" in shown
