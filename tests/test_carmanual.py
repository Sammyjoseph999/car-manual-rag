"""Tests on a small made-up manual. No network access or model downloads needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carmanual.assistant import NOT_FOUND, WarningAssistant  # noqa: E402
from carmanual.evaluate import evaluate, exact_questions, split_entries  # noqa: E402
from carmanual.parse import page_text, parse_warnings, split_fixed  # noqa: E402
from carmanual.retrieve import Index, expand_abbreviations, warning_text  # noqa: E402
from carmanual.urgency import classify_urgency  # noqa: E402

HTML = """<html><body>
<table>
  <tr><td><p>Warning Message</p></td><td><p>Procedure</p></td></tr>
  <tr><td><p>Wiper Motor Fault</p></td><td><p>Indicates the wiper motor has failed.
      Please consult a repairer as soon as possible.</p></td></tr>
  <tr><td><p>Coolant Level Low</p></td><td><p>Stop the vehicle when safe and switch off the engine.</p></td></tr>
</table>
<table>
  <tr><td>Warning Message</td><td>Procedure</td></tr>
  <tr><td>Washer Fluid Low</td><td>Top up the washer fluid reservoir.</td></tr>
  <tr><td>Wiper Motor Fault</td><td>Repeated on a later page.</td></tr>
  <tr><td>Incomplete row</td><td></td></tr>
</table></body></html>"""

RECORDS = parse_warnings(HTML)


class KeywordEmbedder:
    VOCAB = ["wiper", "coolant", "washer", "engine", "fluid", "fault"]

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vectors = np.array([[text.lower().count(word) for word in self.VOCAB] for text in texts], dtype="float32") + 1e-3
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_parse_skips_headers_repeats_and_incomplete_rows():
    assert [r["warning"] for r in RECORDS] == ["Wiper Motor Fault", "Coolant Level Low", "Washer Fluid Low"]
    assert RECORDS[0]["procedure"] == "Indicates the wiper motor has failed. Please consult a repairer as soon as possible."


def test_page_text_contains_every_entry():
    text = page_text(HTML)
    assert all(r["warning"] in text and r["procedure"] in text for r in RECORDS)


def test_fixed_chunks_can_cut_an_entry_in_two():
    chunks = split_fixed(page_text(HTML), chunk_size=60, chunk_overlap=0)
    assert "Wiper Motor Fault" in split_entries(RECORDS, chunks)
    assert split_entries(RECORDS, [page_text(HTML)]) == []


@pytest.mark.parametrize("procedure, level", [
    ("As soon as conditions permit, safely stop the vehicle and switch off the engine.", "stop now"),
    ("Contact a repairer immediately.", "stop now"),
    ("Please consult an authorised repairer as soon as possible.", "service soon"),
    ("Top up the washer fluid reservoir.", "information"),
])
def test_urgency_follows_the_manual_wording(procedure, level):
    assert classify_urgency(procedure) == level


def test_index_finds_the_matching_text():
    index = Index(KeywordEmbedder(), ["wiper fault", "coolant engine", "washer fluid"])
    assert index.search("is the washer fluid low?", top_k=1)[0][0] == 2


def test_assistant_quotes_the_manual_and_reports_urgency():
    result = WarningAssistant(KeywordEmbedder(), RECORDS).ask("The coolant warning is on")
    assert result["found"] and result["warning"] == "Coolant Level Low"
    assert result["urgency"] == "stop now"
    assert result["answer"] == "Coolant Level Low: Stop the vehicle when safe and switch off the engine."


def test_assistant_can_rephrase_without_changing_the_match():
    assistant = WarningAssistant(KeywordEmbedder(), RECORDS, rephraser=str.upper)
    assert assistant.ask("washer fluid")["answer"] == "Washer Fluid Low: TOP UP THE WASHER FLUID RESERVOIR."


def test_assistant_declines_when_nothing_matches():
    result = WarningAssistant(KeywordEmbedder(), RECORDS, min_score=0.99).ask("What is the boot capacity?")
    assert result["found"] is False and result["answer"] == NOT_FOUND


def test_evaluate_compares_both_indexes():
    chunks = split_fixed(page_text(HTML), chunk_size=60, chunk_overlap=0)
    rows, summary = evaluate(KeywordEmbedder(), RECORDS, chunks, exact_questions(RECORDS), ks=(1, 3))
    assert len(rows) == 3
    assert summary["hit@1"]["one record per warning"] == 1.0
    assert summary["hit@3"]["fixed-size chunks"] < 1.0


def test_abbreviations_are_spelled_out_in_the_indexed_text():
    assert expand_abbreviations("EPS Assistance Failure") == "EPS (electric power steering) Assistance Failure"
    assert expand_abbreviations("STEPS and TABS") == "STEPS and TABS"
    record = {"warning": "TPMS Fault", "procedure": "Consult a repairer."}
    assert "tyre pressure monitoring system" in warning_text(record)
    assert warning_text(record, expand=False) == "TPMS Fault. Consult a repairer."


def test_assistant_flags_a_close_call():
    records = [{"warning": "Wiper Fault", "procedure": "Consult a repairer."},
               {"warning": "Wiper Motor Fault", "procedure": "Consult a repairer."}]
    result = WarningAssistant(KeywordEmbedder(), records, min_margin=0.5).ask("wiper fault")
    assert result["ambiguous"] is True and len(result["alternatives"]) == 1
    clear = WarningAssistant(KeywordEmbedder(), RECORDS, min_margin=0.05).ask("coolant engine")
    assert clear["ambiguous"] is False and clear["alternatives"] == []
