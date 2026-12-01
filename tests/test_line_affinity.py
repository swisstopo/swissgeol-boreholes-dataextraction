"""Test suite for the line affinity calculator module."""

import pymupdf
import pytest

from extraction.features.stratigraphy.no_sidebar_description_grouping import get_descriptions_blocks
from swissgeol_doc_processing.geometry.geometry_dataclasses import Line, Point
from swissgeol_doc_processing.geometry.line_rtree import GeometricLineRTree
from swissgeol_doc_processing.text.textline import TextLine, TextWord
from swissgeol_doc_processing.text.textline_affinity import get_line_affinity
from swissgeol_doc_processing.utils.file_utils import read_params

page_number = 1
textline1 = TextLine([TextWord(pymupdf.Rect([0, 0, 10, 10]), "Hello", page_number)])
textline2 = TextLine([TextWord(pymupdf.Rect([0, 9, 10, 19]), "World", page_number)])
textline3 = TextLine(
    [TextWord(pymupdf.Rect([0, 37, 10, 47]), "Hey", page_number)]
)  # larger vertical distance to previous blocks
description_lines = [textline1, textline2, textline3]

geometric_lines_cut = [Line(Point(-5, 11), Point(10, 11))]  # spanning line cuts the first and second line
geometric_lines_lefthandside = [Line(Point(-1, 11), Point(3, 11))]  # left-hand side line cuts the same lines
diagonal_line = [Line(Point(-6, 5), Point(-1, 11))]  # right end of diag is in between textlines

material_description_rect = pymupdf.Rect(0, 0, 5, 42)
indentation_base = 0
block_line_ratio = 0.5
left_line_length_threshold = 3

line_detection_params = read_params("line_detection_params.yml")
matching_params = read_params("matching_params.yml")


@pytest.mark.parametrize(
    "geometrical_lines,diagonals,expected_num_block",
    [
        pytest.param([], [], 2, id="no_geom_lines"),
        pytest.param(geometric_lines_cut, [], 3, id="span_line"),
        pytest.param(geometric_lines_lefthandside, [], 3, id="left_line"),
        pytest.param([], diagonal_line, 2, id="diag_line"),
    ],
)
def test_get_description_blocks(geometrical_lines, diagonals, expected_num_block):
    """Test the grouping of description lines into blocks.

    Tests three scenarios:
        1. no geometrical lines: expect 2 blocks (first two lines together as they slightly overlap, third separate)
        2. span line cutting through first two lines: expect 3 blocks (all separate)
        3. left-hand side line cutting through first two lines: expect 3 blocks (all separate)
        4. diagonal line cutting through first two lines: expect 3 blocks (all separate)
    """
    geometric_line_rtree = GeometricLineRTree(geometrical_lines)
    line_affinities = get_line_affinity(
        description_lines,
        material_description_rect,
        geometric_line_rtree,
        line_detection_params,
        diagonals,
        indentation_base,
        block_line_ratio,
        left_line_length_threshold,
    )
    no_sidebar_weights = matching_params["affinity_params"]["no_sidebar"]["weights"]
    blocks = get_descriptions_blocks(description_lines, line_affinities, no_sidebar_weights)

    assert len(blocks) == expected_num_block
