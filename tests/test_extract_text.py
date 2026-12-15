"""Tests for text extraction from PDF pages."""

import pymupdf
import pytest

from swissgeol_doc_processing.text.extract_text import extract_text_lines


@pytest.fixture
def page() -> pymupdf.Page:
    """Provide a single page with one horizontal and one vertical text line."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(pymupdf.Point(100, 100), "horizontal text", fontsize=12)
    page.insert_text(pymupdf.Point(200, 500), "vertical text", fontsize=12, rotate=90)
    return page


@pytest.mark.parametrize(
    ("rotation", "expected_angles"),
    [
        (0, [0.0, -90.0]),
        (90, [90.0, 0.0]),
        (180, [-180.0, 90.0]),
        (270, [-180.0, -90.0]),
    ],
)
def test_extract_text_lines_angle_adjusted_for_page_rotation(
    page: pymupdf.Page, rotation: int, expected_angles: list[float]
) -> None:
    """Text line angles are reported in rotated page space, matching the word rectangles.

    PyMuPDF reports line directions in unrotated page space, so the angle must be adjusted by the page rotation
    to be consistent with the word rectangles (which are already transformed to rotated page space).
    """
    page.set_rotation(rotation)
    lines = extract_text_lines(page)
    assert sorted(line.text_angle for line in lines) == sorted(expected_angles)
    assert all(-180 <= line.text_angle <= 180 for line in lines)
