"""This module contains functionalities to detect table like structures."""

from __future__ import annotations

import dataclasses
import itertools
import logging
from dataclasses import dataclass

import fastquadtree
import pymupdf

from swissgeol_doc_processing.geometry.geometry_dataclasses import Line, Point
from swissgeol_doc_processing.text.textline import TextLine
from swissgeol_doc_processing.text.textline_rtree import TextLineRTree

logger = logging.getLogger(__name__)


@dataclass
class TableStructure:
    """Represents a detected table structure."""

    bounding_rect: pymupdf.Rect
    horizontal_lines: list[Line]
    vertical_lines: list[Line]
    confidence: float
    line_density: float


def detect_structure_lines(
    geometric_lines: list[Line], text_line_rtree: TextLineRTree, table_detection_params: dict
) -> list[StructureLine]:
    """Detect significant horizontal and vertical lines in a document.

    We ignore vertical lines that significantly intersect with any word, since these are likely to be
    grid lines, not lines from a table structure.

    Args:
        geometric_lines (list[Line]): Geometric lines (e.g., from layout analysis).
        text_line_rtree (TextLineRTree): Pre-built R-tree of all text lines on page for spatial queries.
        table_detection_params (dict): Table detection parameters.

    Returns:
        List of detected structure lines
    """
    # Filter and classify lines
    significant_lines = _filter_significant_lines(geometric_lines, table_detection_params)
    structure_lines = _separate_by_orientation(significant_lines, table_detection_params)

    final_lines = []
    for structure_line in structure_lines:
        if structure_line.is_vertical:
            line = structure_line.line
            bbox = pymupdf.Rect(
                min(line.start.x, line.end.x),
                min(line.start.y, line.end.y),
                max(line.start.x, line.end.x),
                max(line.start.y, line.end.y),
            )
            if not any(
                middle_line(text_word.rect).intersects_with(line)
                for text_line in text_line_rtree.query(bbox)
                for text_word in text_line.words
            ):
                final_lines.append(structure_line)
        else:
            final_lines.append(structure_line)

    return final_lines


def middle_line(rect: pymupdf.Rect) -> Line:
    """Returns a horizontal line through the middle of the rectangle.

    Keep a small margin of 25% of the rectangle's height to the left and right edges.
    """
    x_middle = (rect.x0 + rect.x1) / 2
    y_middle = (rect.y0 + rect.y1) / 2
    left = min(rect.x0 + 0.25 * rect.height, x_middle)
    right = max(rect.x1 - 0.25 * rect.height, x_middle)
    return Line(Point(left, y_middle), Point(right, y_middle))


def detect_table_structures(
    page_width: float,
    page_height: float,
    geometric_lines: list[Line],
    text_lines: list[TextLine],
    table_detection_params: dict,
) -> list[TableStructure]:
    """Detect multiple non-overlapping table structures on a page.

    Args:
        page_width (float): The width of the page to analyze.
        page_height (float): The height of the page to analyze.
        geometric_lines (list[Line]): The geometric lines on the page.
        text_lines (list[TextLine]): All text lines on the page.
        table_detection_params (dict): Table detection parameters.

    Returns:
        List of detected table structures
    """
    text_line_rtree = TextLineRTree(text_lines)

    structure_lines = detect_structure_lines(geometric_lines, text_line_rtree, table_detection_params)
    table_candidates = _find_table_structures(
        structure_lines, table_detection_params, page_width, page_height, text_line_rtree
    )

    table_candidates = [
        table
        for table in table_candidates
        if len(table.horizontal_lines) >= 2
        if len(table.vertical_lines) >= 1
        if table.confidence >= table_detection_params["tables"]["min_confidence"]
    ]
    for table in table_candidates:
        logger.debug(f"Detected table structure (confidence: {table.confidence:.3f})")
    return table_candidates


def _filter_significant_lines(lines: list[Line], table_detection_params: dict) -> list[Line]:
    """Filter to keep only significantly long lines that could form table structures."""
    min_length = table_detection_params["tables"]["min_line_length"]

    return [line for line in lines if line.length > min_length]


def _separate_by_orientation(lines: list[Line], table_detection_params: dict) -> list[StructureLine]:
    """Separate lines into horizontal and vertical based on angle and tolerance."""
    angle_tolerance = table_detection_params["tables"]["angle_tolerance"]
    structure_lines = []

    for line in lines:
        # line.angle is a value between -90 and 90
        angle = abs(line.angle)

        # Horizontal lines (close to 0°)
        if angle <= angle_tolerance:
            structure_lines.append(
                StructureLine(
                    start=min(line.start.x, line.end.x),
                    end=max(line.start.x, line.end.x),
                    position=(line.start.y + line.end.y) / 2,
                    is_vertical=False,
                    line=line,
                )
            )
        # Vertical lines (close to 90°)
        elif angle >= 90 - angle_tolerance:
            structure_lines.append(
                StructureLine(
                    start=min(line.start.y, line.end.y),
                    end=max(line.start.y, line.end.y),
                    position=(line.start.x + line.end.x) / 2,
                    is_vertical=True,
                    line=line,
                )
            )

    return structure_lines


@dataclasses.dataclass
class StructureLine:
    """Helper class for representing horizontal and vertical lines in a table structure."""

    start: float
    end: float
    position: float
    is_vertical: bool
    line: Line


def _find_table_structures(
    lines: list[StructureLine],
    table_detection_params: dict,
    page_width: float,
    page_height: float,
    text_line_rtree: TextLineRTree,
) -> list[TableStructure]:
    """Find multiple non-intersecting table structures using region-based detection.

    Args:
        lines: List of structure lines
        table_detection_params: Configuration parameters
        page_width: Page width
        page_height: Page height
        text_line_rtree (TextLineRTree): All text lines on the page as an RTree for efficient spatial querying.

    Returns:
        List of table structures
    """
    # Find line groups using region grouping
    table_regions = _find_table_regions(lines, table_detection_params)

    detected_tables = []
    for region_h_lines, region_v_lines in table_regions:
        # define a minimum structure for a table
        if len(region_h_lines) < 2 or len(region_v_lines) < 2:
            continue

        # Create table structure for this region
        table = _create_table_from_region(
            region_h_lines, region_v_lines, table_detection_params, page_width, page_height, text_line_rtree
        )
        if table.confidence >= table_detection_params["tables"]["min_confidence"]:
            detected_tables.append(table)

    detected_tables = sorted(detected_tables, key=lambda t: t.confidence, reverse=True)

    final_tables = []
    for table in detected_tables:
        # Check if this table overlaps with any already accepted table
        if not _table_overlaps(table, final_tables):
            final_tables.append(table)

    return final_tables


def _find_table_regions(
    lines: list[StructureLine], table_detection_params: dict
) -> list[tuple[list[Line], list[Line]]]:
    """Find regions of connected lines that could form table structures.

    Builds the connected components of the line-connection graph with a union-find. A spatial index
    (quadtree on the segment bounding boxes, dilated by the connection threshold) is used, so that the
    expensive geometric checks only run for line pairs that are close enough to possibly connect, instead
    of comparing every line against every existing group.

    Args:
        lines: List of structure lines
        table_detection_params: Configuration parameters

    Returns:
        List of tuples containing horizontal and vertical lines for each detected region
    """
    if not lines:
        return []

    # Index the lines in a quadtree using their bounding boxes, dilated by the connection threshold.
    connection_threshold = table_detection_params["tables"]["connection_threshold"]
    bboxes = [_connection_bbox(line, connection_threshold) for line in lines]
    min_x = min(bbox.x0 for bbox in bboxes)
    min_y = min(bbox.y0 for bbox in bboxes)
    max_x = max(bbox.x1 for bbox in bboxes)
    max_y = max(bbox.y1 for bbox in bboxes)
    bounds = (min_x, min_y, max(max_x, min_x + 1), max(max_y, min_y + 1))
    line_rtree = fastquadtree.RectQuadTreeObjects(bounds, capacity=8)
    for i, bbox in enumerate(bboxes):
        line_rtree.insert(tuple(bbox), obj=i)

    # Union-find over the lines
    parent = list(range(len(lines)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, line in enumerate(lines):
        bbox = bboxes[i]
        for j in (item.obj for item in line_rtree.query(tuple(bbox))):
            if j > i:
                # Skip the expensive geometric check when both lines already belong to the same component,
                # as merging them would not change the grouping anyway.
                root_i, root_j = find(i), find(j)
                if root_i != root_j and _lines_connect(line, lines[j], connection_threshold):
                    parent[root_i] = root_j

    # Collect connected components
    groups = {}
    for i, line in enumerate(lines):
        groups.setdefault(find(i), []).append(line)

    # Convert groups to regions with structure requirements
    regions = []
    for group in groups.values():
        group_h_lines = [line.line for line in group if not line.is_vertical]
        group_v_lines = [line.line for line in group if line.is_vertical]

        if len(group_h_lines) >= 1 and len(group_v_lines) >= 1:
            regions.append((group_h_lines, group_v_lines))

    return regions


def _connection_bbox(line: StructureLine, connection_threshold: float) -> pymupdf.Rect:
    """Bounding box of a line segment, dilated by the connection threshold."""
    segment = line.line
    return pymupdf.Rect(
        min(segment.start.x, segment.end.x) - connection_threshold,
        min(segment.start.y, segment.end.y) - connection_threshold,
        max(segment.start.x, segment.end.x) + connection_threshold,
        max(segment.start.y, segment.end.y) + connection_threshold,
    )


def _lines_connect(line: StructureLine, other: StructureLine, connection_threshold: float) -> bool:
    """Connection check combining line intersection, endpoint proximity and T-junction check.

    Args:
        line: The first line to check
        other: The second line to check
        connection_threshold: Distance threshold for the proximity checks
    Returns:
        True if the lines connect, False otherwise
    """
    # 1. Check line intersection
    if line.line.intersects_with(other.line):
        return True

    # 2. Check endpoint proximity with Euclidean distance
    for p1, p2 in itertools.product([line.line.start, line.line.end], [other.line.start, other.line.end]):
        if p1.distance_to(p2) <= connection_threshold:
            return True

    # 3. Check T-junction (point near line)
    for point in [line.line.start, line.line.end]:
        if other.line.point_near_segment(point, connection_threshold):
            return True

    for point in [other.line.start, other.line.end]:
        if line.line.point_near_segment(point, connection_threshold):
            return True

    return False


def _table_overlaps(table: TableStructure, existing_tables: list[TableStructure]) -> bool:
    """Overlap check using bounding box intersection."""
    return any(table.bounding_rect.intersects(existing_table.bounding_rect) for existing_table in existing_tables)


def _create_table_from_region(
    horizontal_lines: list[Line],
    vertical_lines: list[Line],
    table_detection_params: dict,
    page_width: float,
    page_height: float,
    text_line_rtree: TextLineRTree,
) -> TableStructure | None:
    """Create a table structure from a region of connected lines.

    Args:
        horizontal_lines: Horizontal lines in this region
        vertical_lines: Vertical lines in this region
        table_detection_params: Configuration parameters
        page_width: Page width
        page_height: Page height
        text_line_rtree (TextLineRTree): All text lines on the page as an RTree for efficient spatial querying.

    Returns:
        TableStructure object or None
    """
    all_lines = horizontal_lines + vertical_lines
    if not all_lines:
        return None

    # Calculate bounding box of this region
    min_x = min(min(line.start.x, line.end.x) for line in all_lines)
    max_x = max(max(line.start.x, line.end.x) for line in all_lines)
    min_y = min(min(line.start.y, line.end.y) for line in all_lines)
    max_y = max(max(line.start.y, line.end.y) for line in all_lines)

    # Create bounding rectangle for this specific region
    bounding_rect = pymupdf.Rect(min_x, min_y, max_x, max_y)

    # Calculate metrics
    area = bounding_rect.width * bounding_rect.height
    # Normalize the area
    line_density = len(horizontal_lines + vertical_lines) / (area / 10000) if area > 0 else 0

    confidence = _calculate_structure_confidence(
        bounding_rect,
        horizontal_lines,
        vertical_lines,
        table_detection_params,
        page_width,
        page_height,
        text_line_rtree,
    )

    return TableStructure(
        bounding_rect=bounding_rect,
        horizontal_lines=horizontal_lines,
        vertical_lines=vertical_lines,
        confidence=confidence,
        line_density=line_density,
    )


def _calculate_structure_confidence(
    rect: pymupdf.Rect,
    h_lines: list[Line],
    v_lines: list[Line],
    table_detection_params: dict,
    page_width: float,
    page_height: float,
    text_line_rtree: TextLineRTree,
) -> float:
    """Calculate confidence score for the table structure.

    Args:
        rect: Bounding rectangle of the table structure
        h_lines: List of horizontal lines in the structure
        v_lines: List of vertical lines in the structure
        table_detection_params: Configuration parameters
        page_width: Page width
        page_height: Page height
        text_line_rtree (TextLineRTree): All text lines on the page as an RTree for efficient spatial querying.

    Returns:
        Confidence score between 0 and 1
    """
    area = rect.width * rect.height
    table_config = table_detection_params.get("tables", {})

    # Size score - larger tables are more likely to be significant
    if page_width and page_height:
        page_area = page_width * page_height
        area_ratio = area / page_area
        area_scoring = table_config.get("area_scoring", {})
        size_score = min(area_scoring.get("area_weights"), area_ratio / area_scoring.get("min_table_area_ratio"))
    else:
        # Fallback to 0 if no page dimensions are available
        size_score = 0

    # Line structure score - more lines indicate better structure
    line_scoring = table_config.get("line_scoring", {})
    total_lines = len(h_lines) + len(v_lines)
    line_score = min(line_scoring.get("line_weights"), total_lines / line_scoring.get("max_n_lines_bonus"))

    # Text bonus score - bonus for text content within the table structure
    text_bonus = 0.0
    if text_within := text_line_rtree.query(rect):
        text_scoring = table_config.get("text_scoring", {})
        text_bonus = min(text_scoring.get("text_weights"), len(text_within) * text_scoring.get("text_presence_weight"))

    # Weighted combination
    total_confidence = size_score + line_score + text_bonus

    return min(1.0, total_confidence)
