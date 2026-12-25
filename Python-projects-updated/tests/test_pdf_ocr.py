from types import SimpleNamespace

import fitz
import pytest

import pdf_ocr


@pytest.fixture
def assistant():
    # Skip __init__ so the tests need no API key or network
    a = object.__new__(pdf_ocr.DocumentAssistant)
    a.total_pages = 10
    a.context_data = []
    a.doc_name = ""
    return a


def test_latex_is_converted_to_unicode():
    assert pdf_ocr._strip_latex(r"$\alpha \leq \beta$") == "α ≤ β"


@pytest.mark.parametrize("text, expected", [
    ("Solve x + 2 = 5", "math"),
    ("Describe the water cycle", "text"),
])
def test_classify_content(text, expected):
    assert pdf_ocr.classify_content(text) == expected


def test_page_range_is_capped_at_batch_size(assistant):
    pages = assistant._extract_explicit_pages("summarize pages 2-9")
    assert pages == [2, 3, 4]


def test_out_of_range_page_is_ignored(assistant):
    assert assistant._extract_explicit_pages("page 99") == []


def test_pdf_pages_are_rendered(assistant, tmp_path):
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.new_page()
    doc.save(path)
    doc.close()

    assert assistant.load_file(str(path))
    assert [p["page"] for p in assistant.context_data] == [1, 2]


def test_missing_file_returns_false(assistant):
    assert not assistant.load_file("no_such_file.pdf")


def test_api_errors_other_than_rate_limits_are_raised():
    def fail(**kwargs):
        raise ValueError("bad request")

    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=fail)))

    with pytest.raises(ValueError):
        pdf_ocr._api_call(client)
