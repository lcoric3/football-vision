"""Poligonalni ROI: point-in-polygon uz toleranciju (aut-linija/golova linija)."""

from video_analysis.video_io import draw_polygon_preview, point_in_polygon_with_tolerance

import numpy as np
import pytest

SQUARE = ((0, 0), (100, 0), (100, 100), (0, 100))


def test_point_clearly_inside_is_inside():
    assert point_in_polygon_with_tolerance((50, 50), SQUARE) is True


def test_point_clearly_outside_is_outside():
    assert point_in_polygon_with_tolerance((150, 50), SQUARE) is False


def test_point_on_boundary_is_inside_with_zero_tolerance():
    # cv2.pointPolygonTest vraca ~0 za tocku na rubu - treba biti prihvacena (>= 0).
    assert point_in_polygon_with_tolerance((0, 50), SQUARE, tolerance_px=0.0) is True


def test_point_just_outside_rejected_without_tolerance():
    assert point_in_polygon_with_tolerance((-2, 50), SQUARE, tolerance_px=0.0) is False


def test_point_just_outside_accepted_with_tolerance():
    """Igrac na aut-liniji / golman na golovoj liniji: bounding box moze
    procijeniti tocku stopala nekoliko piksela izvan stvarne linije terena -
    tolerancija to ne smije tretirati kao 'izvan terena'."""
    assert point_in_polygon_with_tolerance((-2, 50), SQUARE, tolerance_px=5.0) is True


def test_point_far_outside_still_rejected_with_small_tolerance():
    assert point_in_polygon_with_tolerance((-20, 50), SQUARE, tolerance_px=5.0) is False


def test_requires_at_least_three_vertices():
    with pytest.raises(ValueError):
        point_in_polygon_with_tolerance((1, 1), ((0, 0), (1, 1)))


def test_draw_polygon_preview_does_not_mutate_input_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    original = frame.copy()

    annotated = draw_polygon_preview(frame, SQUARE)

    assert np.array_equal(frame, original)
    assert not np.array_equal(annotated, original)  # nesto je stvarno nacrtano
