"""This module provides an efficient spatial index for geometric lines."""

import fastquadtree

from swissgeol_doc_processing.geometry.geometry_dataclasses import Line


class GeometricLineRTree:
    """Small wrapper around fastquadtree.RectQuadTreeObjects for geometric line collections.

    This class indexes each line by its **axis-aligned bounding box**. Queries return all lines whose bounding box
    intersects the query rectangle.

    In contrast, `LinesQuadTree` indexes each line by its **two endpoints** and supports finding lines that start
    or end near a given region. Use `GeometricLineRTree` when you need to find lines that overlap or cross a
    rectangular region (e.g., lines between two text lines). Use `LinesQuadTree` when you need to find lines whose
    endpoints are close to another line (e.g., for merging collinear lines).
    """

    def __init__(self, geometric_lines: list[Line]):
        bounds = (0, 0, 1, 1)
        if geometric_lines:
            min_x = min(min(line.start.x, line.end.x) for line in geometric_lines)
            max_x = max(max(line.start.x, line.end.x) for line in geometric_lines)
            min_y = min(min(line.start.y, line.end.y) for line in geometric_lines)
            max_y = max(max(line.start.y, line.end.y) for line in geometric_lines)
            if min_x == max_x:
                max_x += 1
            if min_y == max_y:
                max_y += 1
            bounds = (min_x, min_y, max_x, max_y)

        self.line_rtree = fastquadtree.RectQuadTreeObjects(bounds, capacity=8)
        for line in geometric_lines:
            bbox = (
                min(line.start.x, line.end.x),
                min(line.start.y, line.end.y),
                max(line.start.x, line.end.x),
                max(line.start.y, line.end.y),
            )
            self.line_rtree.insert(bbox, obj=line)

    def query(self, rect: tuple[float, float, float, float]) -> list[Line]:
        """Efficiently finds all geometric lines whose bounding box intersects with the given rectangle.

        Unlike `LinesQuadTree.neighbouring_lines`, this returns lines whose **bounding box** intersects the query
        rectangle, regardless of where their endpoints lie.

        Args:
            rect (tuple[float, float, float, float]): A tuple (x0, y0, x1, y1) defining the query rectangle.

        Returns:
            list[Line]: The geometric lines whose bounding box intersects the query rectangle.
        """
        return [item.obj for item in self.line_rtree.query(rect)]
