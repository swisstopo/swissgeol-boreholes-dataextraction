"""Contains the main extraction pipeline for stratigraphy."""

import dataclasses
import logging
import re
import statistics

import pymupdf

from extraction.features.extracted_borehole import ExtractedBorehole
from extraction.features.material_descriptions.find import MaterialDescriptionExtractor
from extraction.features.stratigraphy.borehole_candidate import BoreholeCandidate
from extraction.features.stratigraphy.depth_description_alignment import match_lines_to_interval
from extraction.features.stratigraphy.interval.depth_column_entry_extractor import DepthColumnEntryExtractor
from extraction.features.stratigraphy.interval.interval import IntervalBlockPair
from extraction.features.stratigraphy.layer.layer import Layer, LayerDepths
from extraction.features.stratigraphy.layer.page_bounding_boxes import PageBoundingBoxes
from extraction.features.stratigraphy.no_sidebar_description_grouping import get_descriptions_blocks
from extraction.features.stratigraphy.sidebar.classes.protocol_sidebar import ProtocolSidebar
from extraction.features.stratigraphy.sidebar.classes.sidebar import (
    Sidebar,
    SidebarNoise,
    SidebarQualityMetrics,
    noise_count,
)
from extraction.features.stratigraphy.sidebar.extractor.a_above_b_sidebar_extractor import (
    AAboveBSidebarExtractor,
)
from extraction.features.stratigraphy.sidebar.extractor.a_to_b_sidebar_extractor import (
    AToBSidebarExtractor,
)
from extraction.features.stratigraphy.sidebar.extractor.layer_identifier_sidebar_extractor import (
    LayerIdentifierSidebarExtractor,
)
from extraction.features.stratigraphy.sidebar.extractor.protocol_sidebar_extractor import (
    ProtocolSidebarExtractor,
)
from extraction.features.stratigraphy.sidebar.extractor.spulprobe_sidebar_extractor import SpulprobeSidebarExtractor
from extraction.features.stratigraphy.sidebarentry.depth_column_entry import DepthColumnEntry
from swissgeol_doc_processing.geometry.geometry_dataclasses import Line
from swissgeol_doc_processing.geometry.line_detection import LineDetectionResult
from swissgeol_doc_processing.geometry.line_rtree import GeometricLineRTree
from swissgeol_doc_processing.text.find_description import get_description_lines
from swissgeol_doc_processing.text.matching_params_analytics import MatchingParamsAnalytics
from swissgeol_doc_processing.text.textblock import (
    MaterialDescription,
    MaterialDescriptionLine,
)
from swissgeol_doc_processing.text.textline import TextLine, TextWord
from swissgeol_doc_processing.text.textline_affinity import get_line_affinity
from swissgeol_doc_processing.text.textline_rtree import TextLineRTree
from swissgeol_doc_processing.utils.data_extractor import FeatureOnPage
from swissgeol_doc_processing.utils.strip_log_detection import StripLog, StripLogSection
from swissgeol_doc_processing.utils.table_detection import TableStructure, middle_line

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class MaterialDescriptionLineClassification:
    """Classification of the text lines on a page w.r.t. material description expressions.

    This classification is independent of any sidebar, so it can be computed once and re-used by all
    MaterialDescriptionExtractor instances.
    """

    horizontal_text_lines: list[TextLine]
    is_not_description: list[TextLine]
    candidate_description: list[TextLine]
    is_description: list[TextLine]


class BoreholeExtractor:
    """Class with methods to extract boreholes by combining an optional sidebar with a material description rect."""

    def __init__(
        self,
        lines: list[TextLine],
        line_detection_result: LineDetectionResult,
        table_structures: list[TableStructure],
        strip_logs: list[StripLog],
        language: str,
        page_number: int,
        page_width: float,
        page_height: float,
        line_detection_params: dict,
        analytics: MatchingParamsAnalytics = None,
        **matching_params: dict,
    ):
        """Creates a new BoreholeExtractor.

        Args:
            lines (list[TextLine]): all the text lines on the page.
            line_detection_result (LineDetectionResult): Results of the line detection algorithm.
            table_structures (list[TableStructure]): The identified table structures of the page.
            strip_logs (list[StripLog]): The identified strip logs of the page.
            language (str): The language of the page.
            page_number (int): The page number.
            page_width (float): The width of the page.
            page_height (float): The height of the page.
            line_detection_params (dict): The parameters for line detection.
            analytics (MatchingParamsAnalytics): The analytics tracker for matching parameters.
            **matching_params (dict): Additional parameters for the matching pipeline.
        """
        self.lines = lines
        self.long_or_horizontal_lines = line_detection_result.long_or_horizontal_lines
        self.geometric_line_rtree = GeometricLineRTree(line_detection_result.all_geometric_lines)
        self.table_structures = table_structures
        self.strip_logs = strip_logs  # added for future usage
        self.language = language
        self.page_number = page_number
        self.page_width = page_width
        self.page_height = page_height
        self.line_detection_params = line_detection_params
        self.analytics = analytics
        self.matching_params = matching_params
        self.processed_lines = _split_text_lines_by_table_structures(lines, table_structures)

        # Lazily computed and cached on the first _find_all_material_description_candidates() call, so that pages
        # without any sidebar/table/strip log candidates don't pay the keyword matching cost.
        self._material_description_line_classification: MaterialDescriptionLineClassification | None = None

    @property
    def material_description_line_classification(self) -> MaterialDescriptionLineClassification:
        """Classify the text lines on the page w.r.t. material description expressions (computed lazily, then cached).

        Returns:
            MaterialDescriptionLineClassification: The text lines split according to whether they match the
            excluding/including material description expressions.
        """
        if self._material_description_line_classification is None:
            horizontal_text_lines = [
                line
                for line in self.processed_lines
                if abs(line.text_angle) < 10 and not re.fullmatch(r"[\d\s.,\-/]+", line.text.strip())
            ]
            is_not_description = []
            candidate_description = []
            for line in horizontal_text_lines:
                if line.is_description(self.matching_params, self.language, self.analytics, search_excluding=True):
                    is_not_description.append(line)
                else:
                    candidate_description.append(line)
            is_description = [
                line
                for line in candidate_description
                if line.is_description(self.matching_params, self.language, self.analytics, search_excluding=False)
                and line not in is_not_description
            ]
            self._material_description_line_classification = MaterialDescriptionLineClassification(
                horizontal_text_lines=horizontal_text_lines,
                is_not_description=is_not_description,
                candidate_description=candidate_description,
                is_description=is_description,
            )
        return self._material_description_line_classification

    def process_page(self) -> list[ExtractedBorehole]:
        """Process a single page of a pdf.

        Finds all descriptions and depth intervals on the page and matches them.

        Returns:
            list[ExtractedBorehole]: The extracted boreholes from the page.
        """
        valid_candidates = self._extract_filtered_borehole_candidates()
        candidate_without_sidebar = self._extract_borehole_without_sidebar()
        if candidate_without_sidebar and not any(
            candidate_without_sidebar.bounding_box.intersects(other_candidate.bounding_box)
            for other_candidate in valid_candidates
        ):
            # add the material descriptions without sidebar if there is no intersection with any of the already
            # constructed valid boreholes
            valid_candidates.append(candidate_without_sidebar)

        return [candidate.borehole for candidate in valid_candidates]

    def _filter_by_intersections(self, candidates: list[BoreholeCandidate]) -> list[BoreholeCandidate]:
        """Remove candidates that intersect with higher-scoring candidates."""
        kept_candidates = []

        for candidate in candidates:
            # Check if this pair intersects with any already-kept (higher-scoring) pair
            intersects = any(
                candidate.bounding_box.intersects(kept_candidate.bounding_box) for kept_candidate in kept_candidates
            )

            # Only keep if no conflicts found
            if not intersects:
                kept_candidates.append(candidate)

        return kept_candidates

    def _create_borehole_from_pair(self, sidebar: Sidebar | None, rect: pymupdf.Rect) -> ExtractedBorehole | None:
        """Create an ExtractedBorehole from an optional sidebar and a material descriptions bounding box."""
        bounding_boxes = PageBoundingBoxes.from_sidebar_and_rect(sidebar, rect, self.page_number)

        interval_block_pairs = self._get_interval_block_pairs(sidebar, rect)
        # For protocol sidebars, every depth entry must have a matched description.
        if (
            sidebar
            and isinstance(sidebar, ProtocolSidebar)
            and not all(ibp.block.lines for ibp in interval_block_pairs)
        ):
            return None

        borehole_layers = [
            Layer(
                material_description=MaterialDescription(
                    text=pair.block.text,
                    lines=[
                        FeatureOnPage(
                            feature=MaterialDescriptionLine(text=text_line.text),
                            rect=text_line.rect,
                            page_number=text_line.page_number,
                        )
                        for text_line in pair.block.lines
                    ],
                ),
                depths=LayerDepths.from_interval(pair.depth_interval) if pair.depth_interval else None,
            )
            for pair in interval_block_pairs
        ]

        borehole_layers_with_description = [layer for layer in borehole_layers if layer.description_nonempty()]

        min_layers = self.matching_params["min_num_layers"]
        if sidebar and isinstance(sidebar, ProtocolSidebar):
            min_layers = self.matching_params.get("protocol_min_num_layers", min_layers)
        if len(borehole_layers_with_description) < min_layers:
            return None

        return ExtractedBorehole(borehole_layers, [bounding_boxes])  # takes a list of bounding boxes

    def _get_interval_block_pairs(
        self, sidebar: Sidebar | None, material_description_rect: pymupdf.Rect
    ) -> list[IntervalBlockPair]:
        """Get the interval block pairs for a given material description rect with sidebar.

        Args:
            sidebar (Sidebar | None): An optional sidebar.
            material_description_rect (pymupdf.Rect): The bounding box of the material descriptions.

        Returns:
            list[IntervalBlockPair]: The interval block pairs.
        """
        description_lines = get_description_lines(self.processed_lines, material_description_rect)

        if sidebar is not None:
            # remove description words that are already part of the sidebar
            clean_description_lines = []
            for text_line in description_lines:
                clean_words = [
                    word
                    for word in text_line.words
                    if not any(entry.rect.contains(word.rect) for entry in sidebar.entries)
                ]
                if len(clean_words) > 0:
                    clean_description_lines.append(TextLine(words=clean_words, text_angle=text_line.text_angle))
            description_lines = clean_description_lines

        diagonals = self.get_diagonals_near_textlines(description_lines, self.line_detection_params)

        # Compute indentation base for better affinity computation
        # We expect that at least the first description line of every layer should be at the base.
        if sidebar and description_lines:
            num_depth_intervals = len(sidebar.get_interval_zone())
            num_description_lines = len(description_lines)

            if num_description_lines > num_depth_intervals:
                # Sort description lines by x0 (leftmost position) to find the indentation base
                sorted_by_x0 = sorted(description_lines, key=lambda line: line.rect.x0)
                indentation_base = sorted_by_x0[num_depth_intervals - 1].rect.x0
            else:
                indentation_base = max(line.rect.x0 for line in description_lines)
        else:
            indentation_base = 0

        line_affinities = get_line_affinity(
            description_lines,
            material_description_rect,
            self.geometric_line_rtree,
            self.line_detection_params,
            diagonals,
            indentation_base=indentation_base,
            block_line_ratio=self.matching_params["block_line_ratio"],
            left_line_length_threshold=self.matching_params["left_line_length_threshold"],
        )

        if sidebar:
            return match_lines_to_interval(
                sidebar,
                description_lines,
                line_affinities,
                diagonals,
                self.matching_params["protocol_great_match_threshold"],
            )
        else:
            no_sidebar_weights = self.matching_params["affinity_params"]["no_sidebar"]["weights"]
            return [
                IntervalBlockPair(depth_interval=None, block=text_block)
                for text_block in get_descriptions_blocks(description_lines, line_affinities, no_sidebar_weights)
            ]

    def _find_layer_identifier_candidates(self) -> list[BoreholeCandidate]:
        layer_identifier_sidebars = LayerIdentifierSidebarExtractor.from_lines(self.lines, self.table_structures)
        candidates = []
        for layer_identifier_sidebar in layer_identifier_sidebars:
            if candidate := self._find_borehole_candidate(layer_identifier_sidebar):
                candidates.append(candidate)
        return candidates

    def _has_valid_description_match(self, sidebar_noise: SidebarNoise) -> bool:
        """Return True if the sidebar can form at least one plausible sidebar/description pair.

        Args:
            sidebar_noise (SidebarNoise): The sidebar noise object containing the sidebar and its noise count.

        Returns:
            bool: True if a valid description match is found, False otherwise.
        """
        candidate_rects = self._find_all_material_description_candidates(sidebar_noise.sidebar)

        return any(sidebar_noise.score_match(rect) >= 0 for rect in candidate_rects)

    def _should_block_protocol_with_a_above_b(
        self,
        a_above_b_sidebars_noise: list[SidebarNoise],
    ) -> bool:
        """Return True if protocol extraction should be skipped because a usable AAboveB exists."""
        return any(self._has_valid_description_match(sidebar_noise) for sidebar_noise in a_above_b_sidebars_noise)

    def _find_depth_sidebar_candidates(self) -> list[BoreholeCandidate]:
        if not self.lines:
            return []

        line_rtree = TextLineRTree(self.lines)

        # create sidebars with noise count
        spulprobe_sidebars = SpulprobeSidebarExtractor.find_in_lines(self.lines, self.table_structures)
        sidebars_noise: list[SidebarNoise] = [
            SidebarNoise(sidebar=sidebar, noise_count=noise_count(sidebar, line_rtree))
            for sidebar in spulprobe_sidebars
        ]
        used_entry_rects = {entry.rect for sidebar in spulprobe_sidebars for entry in sidebar.entries}

        a_to_b_sidebars = AToBSidebarExtractor.find_in_lines(self.lines, self.table_structures)
        sidebars_noise.extend(
            [
                SidebarNoise(sidebar=sidebar, noise_count=noise_count(sidebar, line_rtree))
                for sidebar in a_to_b_sidebars
            ]
        )
        for column in a_to_b_sidebars:
            for entry in column.entries:
                used_entry_rects.add(entry.rect)

        # For every line, keep words from the start and from the end of the line as long as a DepthColumnEntry
        # could be constructed from the word or the word length is at most 1. If the forward pass goes through the
        # full line, the backward pass is empty. These words are potential depth entries for AAboveB and protocol
        # sidebars.
        def take_while_potential_depth_entry(words: list[TextWord]) -> list[DepthColumnEntry | None]:
            result = []
            for word in words:
                entry = DepthColumnEntryExtractor.find_in_word(word)
                if entry is None and len(word.text) > 1:
                    break
                result.append(entry)
            return result

        entries: list[DepthColumnEntry] = []
        for line in self.processed_lines:
            leading = take_while_potential_depth_entry(line.words)
            trailing = take_while_potential_depth_entry(line.words[len(leading) :][::-1])
            for entry in leading + trailing:
                if entry is not None:
                    entries.append(entry)
        entries = sorted(entries, key=lambda entry: entry.rect.y0)

        a_above_b_sidebars_noise = AAboveBSidebarExtractor.find_in_entries(
            entries,
            line_rtree,
            self.table_structures,
            list(used_entry_rects),
            sidebar_params=self.matching_params["depth_column_params"],
        )
        sidebars_noise.extend(a_above_b_sidebars_noise)

        for sidebar_noise in a_above_b_sidebars_noise:
            for entry in sidebar_noise.sidebar.entries:
                used_entry_rects.add(entry.rect)

        block_protocol = self._should_block_protocol_with_a_above_b(a_above_b_sidebars_noise)

        if not block_protocol:
            protocol_sidebars_noise = ProtocolSidebarExtractor.find_in_entries(
                entries,
                self.lines,
                line_rtree,
                list(used_entry_rects),
                self.table_structures,
                sidebar_params=self.matching_params["affinity_params"]["protocol"],
            )
            sidebars_noise.extend(protocol_sidebars_noise)

        # assign all sidebar to their best match
        return self._match_sidebars_to_description_rects(sidebars_noise)

    def _find_all_material_description_candidates(self, sidebar: Sidebar | None) -> list[pymupdf.Rect]:
        """Find all material description candidates on the page.

        Args:
            sidebar (Sidebar | None): The sidebar for which we want to find the material descriptions.

        Returns:
            list[pymupdf.Rect]: A list of candidate rectangles for material descriptions.
        """
        classification = self.material_description_line_classification
        extractor = MaterialDescriptionExtractor(
            sidebar,
            horizontal_text_lines=classification.horizontal_text_lines,
            is_not_description=classification.is_not_description,
            candidate_description=classification.candidate_description,
            is_description=classification.is_description,
            matching_params=self.matching_params,
        )
        return extractor.find_candidates()

    def _find_borehole_candidate(self, sidebar: Sidebar | None) -> BoreholeCandidate | None:
        """Create a borehole candidate by finding the best material description column for a given depth column.

        Args:
            sidebar (Sidebar | None): The sidebar to be associated with the material descriptions.

        Returns:
            BoreholeCandidate | None: The selected borehole candidate (if any).
        """
        sidebar_noise = None if sidebar is None else SidebarNoise(sidebar, noise_count=0)
        candidate_boreholes = []
        for rect in self._find_all_material_description_candidates(sidebar):
            if borehole := self._create_borehole_from_pair(sidebar, rect):
                candidate_boreholes.append(BoreholeCandidate.from_pair(borehole, sidebar_noise))

        if len(candidate_boreholes) == 0:
            return None
        if sidebar:
            return max(candidate_boreholes, key=lambda candidate: candidate.score)
        else:
            return candidate_boreholes[0]

    def _match_sidebars_to_description_rects(self, sidebars_noise: list[SidebarNoise]) -> list[BoreholeCandidate]:
        """Matches sidebar objects to material description rectangles based on score.

        The algorithm performs greedy matching: each sidebar is paired with the material description rectangle that
        yields the highest score. If the top-scoring rectangle is already matched to another sidebar, the next
        best is considered, and so on. If all potential rectangles are taken, the highest-scoring one is still
        assigned as a default (allowing multiple sidebars to share the same rectangle if necessary).

        Parameters:
            sidebars_noise (List[SidebarNoise]): List of sidebar objects to match.

        Returns:
            List[BoreholeCandidate]: List of candidate boreholes constructed from matched pairs.
        """
        sidebar_boreholes: dict[int, list[BoreholeCandidate]] = dict()

        for sidebar_index, sn in enumerate(sidebars_noise):
            candidate_boreholes = []
            for rect in self._find_all_material_description_candidates(sn.sidebar):
                if borehole := self._create_borehole_from_pair(sn.sidebar, rect):
                    candidate_boreholes.append(BoreholeCandidate.from_pair(borehole, sn))

            sidebar_boreholes[sidebar_index] = candidate_boreholes

        selected_boreholes = []
        used_sidebars_idx = set()

        def no_intersection(candidate: BoreholeCandidate, selected_boreholes: list[BoreholeCandidate]) -> bool:
            """Check if the bounding boxes of the candidate do not intersect with selected candidates."""
            joined_rect = candidate.bounding_box
            return all((joined_rect & other_candidate.bounding_box).is_empty for other_candidate in selected_boreholes)

        # Step 1: Greedy match based on max scores
        while available_boreholes := [
            (sidebar_index, sidebar_boreholes[sidebar_index][borehole_index])
            for sidebar_index, boreholes_for_sidebar in sidebar_boreholes.items()
            if sidebar_index not in used_sidebars_idx
            for borehole_index, candidate in enumerate(boreholes_for_sidebar)
            if no_intersection(candidate, selected_boreholes)
        ]:
            # Get best available match
            best_sidebar_index, best_borehole = max(available_boreholes, key=lambda pair: pair[1].score)
            selected_boreholes.append(best_borehole)
            used_sidebars_idx.add(best_sidebar_index)

        # Step 2: Assign remaining sidebars (if any) to best match
        remaining_sidebars_idx = [s_idx for s_idx in range(len(sidebars_noise)) if s_idx not in used_sidebars_idx]
        for sidebar_index in remaining_sidebars_idx:
            if candidates := sidebar_boreholes[sidebar_index]:
                best_candidate = max(candidates, key=lambda candidate: candidate.score)
                selected_boreholes.append(best_candidate)
        return selected_boreholes

    def get_diagonals_near_textlines(
        self, description_lines: list[TextLine], line_detection_params: dict
    ) -> list[Line]:
        """Retrieves the diagonal lines that are near description lines.

        Those diagonal lines indicate that the textline should be matched to an interval higher or below, and not the
        one directly in front of it.

        Args:
            description_lines (list[TextLine]): The description lines.
            line_detection_params (dict): The parameters for line detection.

        Returns:
            list[Line]: The diagonal connectors.
        """
        min_x0 = min([line.rect.x0 for line in description_lines])
        median_text_height = statistics.median([line.rect.height for line in description_lines])
        min_y0 = min([line.rect.y0 for line in description_lines])
        max_y1 = max([line.rect.y1 for line in description_lines])

        start_min_x0 = min_x0 - 6 * median_text_height

        # Zone where we will look for diagonal line ends, between the strip logs and material descriptions.
        end_search_zone = pymupdf.Rect(min_x0 - median_text_height, min_y0, min_x0 + 3 * median_text_height, max_y1)

        def strip_log_section_conflicts(strip_log_section: StripLogSection, line: Line) -> bool:
            # check with individual strip log sections instead of the entire strip log bounding box, in order to be
            # more accurate on skewed pages e.g. GeoQuat A359.pdf
            relevant_strip_log = (
                strip_log_section.bbox.y0 <= line.start.y <= strip_log_section.bbox.y1
                and strip_log_section.bbox.x0 < line.end.x
            )

            # a diagonal can start inside the strip log, as long as 2/3 the line is to the right of the strip log
            return relevant_strip_log and (line.end.x + 2 * line.start.x) / 3 <= strip_log_section.bbox.x1

        # vertical and horizontal lines are likely noise
        angle_threshold = line_detection_params["diagonals_params"]["angle_threshold"]
        # Query the spatial index for lines whose bounding box overlaps the diagonal search region
        search_rect = (start_min_x0, min_y0, end_search_zone.x1, max_y1)
        diagonals = [
            g_line
            for g_line in self.geometric_line_rtree.query(search_rect)
            if start_min_x0 <= g_line.start.x <= min_x0
            and end_search_zone.contains(g_line.end.tuple)
            and not any(
                strip_log_section_conflicts(section, g_line)
                for strip_log in self.strip_logs
                for section in strip_log.sections
            )
            and not g_line.is_vertical(angle_threshold)
            and not g_line.is_horizontal(angle_threshold)
            and g_line.length > median_text_height / 2
        ]

        if len(diagonals):
            # all diagonals are expected to have a similar width, outliers are thrown out
            median_horizontal_width = statistics.median([diagonal.end.x - diagonal.start.x for diagonal in diagonals])
            diagonals = [
                diagonal
                for diagonal in diagonals
                if 0.5 * median_horizontal_width < diagonal.end.x - diagonal.start.x < median_horizontal_width * 1.5
            ]

        return diagonals

    def _extract_borehole_without_sidebar(self) -> BoreholeCandidate | None:
        """Extract material descriptions without a sidebar (if there is strong enough evidence).

        Returns:
            An optional BoreholeCandidate object, which will not have a sidebar.
        """
        # only allow sidebar=None fallback if strong evidence exists
        has_table = bool(self.table_structures)
        has_striplog = bool(self.strip_logs)
        if has_table or has_striplog:
            borehole_candidate = self._find_borehole_candidate(sidebar=None)
            if borehole_candidate and (
                has_striplog
                or any(
                    table.bounding_rect.intersects(borehole_candidate.material_description_rect)
                    for table in self.table_structures
                )
            ):
                return borehole_candidate

        logger.debug(
            "Page %s: skipping description-only fallback (insufficient evidence)",
            self.page_number,
        )
        return None

    def _extract_filtered_borehole_candidates(self) -> list[BoreholeCandidate]:
        """Extract and filter borehole candidates using the common pipeline.

        Returns:
            List of filtered BoreholeCandidate objects, sorted by score (highest first) and filtered by score, table
            criteria, and intersections.
        """
        # Step 1: Find all potential pairs
        candidates = self._find_layer_identifier_candidates()
        candidates.extend(self._find_depth_sidebar_candidates())

        # Step 2: Sort once by score (highest first)
        candidates.sort(key=lambda candidate: candidate.score, reverse=True)

        # Step 3: Apply filter chain
        filtered_candidates = [candidate for candidate in candidates if candidate.score >= 0]
        filtered_candidates = self._filter_by_intersections(filtered_candidates)

        return filtered_candidates

    def extract_sidebars_with_quality_metrics(self) -> SidebarQualityMetrics:
        """Extract all sidebars with quality metrics for classification purposes.

        This method reuses the existing sidebar extraction and matching logic to compute sidebar
        specific metrics

        Returns:
            SidebarQualityMetrics: Quality metrics for all sidebars found on the page.
        """
        # Get filtered pairs (without descriptions without sidebar)
        good_borehole_candidates = self._extract_filtered_borehole_candidates()
        best_candidate_score = max((candidate.score for candidate in good_borehole_candidates), default=0.0)

        return SidebarQualityMetrics(
            number_of_good_sidebars=len(good_borehole_candidates),
            best_sidebar_score=best_candidate_score,
        )


def _split_text_lines_by_table_structures(
    text_lines: list[TextLine], table_structures: list[TableStructure]
) -> list[TextLine]:
    """Split certain text lines into multiple lines based on intersecting vertical table structure lines."""
    processed_lines = []
    for text_line in text_lines:
        text_middle_line = middle_line(text_line.rect)
        partition = [text_line.words]

        for structure in table_structures:
            for line in structure.vertical_lines:
                if line.intersects_with(text_middle_line):
                    new_partition = []
                    for words in partition:
                        words_left = []
                        words_right = []
                        for word in words:
                            if (word.rect.x0 + word.rect.x1) / 2 < (line.start.x + line.end.x) / 2:
                                words_left.append(word)
                            else:
                                words_right.append(word)

                        if len(words_left) > 0:
                            new_partition.append(words_left)
                        if len(words_right) > 0:
                            new_partition.append(words_right)
                    partition = new_partition

        for words in partition:
            text_line = TextLine(words, text_angle=text_line.text_angle)
            processed_lines.append(text_line)

    return processed_lines
