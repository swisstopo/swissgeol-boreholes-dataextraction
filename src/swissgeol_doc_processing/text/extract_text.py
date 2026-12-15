"""Methods for extracting plain text from a PDF document."""

import math
import re

import pymupdf

from swissgeol_doc_processing.text.textline import TextLine, TextWord, rect_union

NUMBER_PATTERN = re.compile(r"^-?\d+([.,]\d+)?$")
PUNCTUATION_PATTERN = re.compile(r"^[?%!><.,/\\-]+$")


def extract_text_lines(page: pymupdf.Page) -> list[TextLine]:
    """Extract all text lines from the page.

    Sometimes, a single lines as identified by PyMuPDF, is still split into separate lines.

    Args:
        page (pymupdf.page): the page to extract text from

    Returns:
        list[TextLine]: A list of text lines.
    """
    return extract_text_lines_from_bbox(page, bbox=None)


def extract_text_lines_from_bbox(page: pymupdf.Page, bbox: pymupdf.Rect | None) -> list[TextLine]:
    """Extract all text lines from the page.

    Sometimes, a single lines as identified by PyMuPDF, is still split into separate lines.

    Args:
        page (pymupdf.page): the page to extract text from
        bbox (pymupdf.Rect | None): the bounding box to extract text from

    Returns:
        list[TextLine]: A list of text lines.
    """
    lines = []
    for block in page.get_text("rawdict", clip=bbox)["blocks"]:
        if "lines" in block:
            for line in block["lines"]:
                x, y = line["dir"]
                text_angle = math.degrees(math.atan2(y, x))
                if page.rotation:
                    # `dir` is in unrotated page space; adjust to rotated space like the char bboxes, keeping
                    # the angle in the documented range of -180 to 180 degrees.
                    text_angle = (text_angle + page.rotation + 180) % 360 - 180

                words = []
                for span in line["spans"]:
                    color = span.get("color")
                    char_rects = []
                    word_text = ""
                    for char in span["chars"]:
                        if char["c"] == " " and len(word_text) > 0:
                            words.append(TextWord(rect_union(char_rects), word_text, page.number + 1, color))
                            word_text = ""
                            char_rects = []
                        if char["c"] != " ":
                            word_text += char["c"]
                            char_rects.append(pymupdf.Rect(char["bbox"]) * page.rotation_matrix)
                    if len(word_text) > 0:
                        words.append(TextWord(rect_union(char_rects), word_text, page.number + 1, color))

                if len(words):
                    lines.append(TextLine(words, text_angle))

    return lines


def filter_header_candidate_lines(lines: list[TextLine], language: str, matching_params: dict) -> list[TextLine]:
    """Remove material description lines, standalone numbers and standalone punctuation from a list of lines.

    Intended for use cases (e.g. document-level classification) where only the "header-like" remainder of
    the page text is of interest, since material descriptions, numeric depth/coordinate values and stray
    punctuation marks make up most of a borehole log's token count without being relevant header content.

    Args:
        lines (list[TextLine]): The text lines to filter, e.g. as returned by `extract_text_lines`.
        language (str): The language of the document, e.g. "de", "fr", "en", "it".
        matching_params (dict): The matching parameters, as used by `TextLine.is_description`.

    Returns:
        list[TextLine]: The filtered text lines, with material description lines removed entirely and
            standalone number/punctuation words removed from the remaining lines.
    """
    header_lines = []
    for line in lines:
        if line.is_description(matching_params, language):
            continue
        remaining_words = [
            word
            for word in line.words
            if not NUMBER_PATTERN.match(word.text) and not PUNCTUATION_PATTERN.match(word.text)
        ]
        if remaining_words:
            header_lines.append(TextLine(remaining_words))
    return header_lines
