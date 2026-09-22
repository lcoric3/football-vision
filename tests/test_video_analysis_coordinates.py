"""CSV koordinate: transformacija iz ROI/crop prostora natrag u izvornu rezoluciju."""

from video_analysis import video_io, visualization


def test_roi_to_source_bbox_adds_offset():
    roi = (100, 50, 400, 300)  # x, y, w, h
    bbox_in_crop = (10.0, 20.0, 30.0, 40.0)

    mapped = video_io.roi_to_source_bbox(bbox_in_crop, roi)

    assert mapped == (110.0, 70.0, 130.0, 90.0)


def test_roi_to_source_bbox_without_roi_is_identity():
    bbox = (1.0, 2.0, 3.0, 4.0)

    assert video_io.roi_to_source_bbox(bbox, None) == bbox


def test_crop_to_roi_shape_matches_roi():
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    roi = (50, 20, 200, 100)  # x, y, w, h

    cropped = video_io.crop_to_roi(frame, roi)

    assert cropped.shape == (100, 200, 3)


def test_foot_point_is_bottom_center_of_bbox():
    bbox = (10.0, 20.0, 30.0, 60.0)

    x, y = visualization.foot_point(bbox)

    assert x == 20.0  # sredina x1..x2
    assert y == 60.0  # donji rub (y2)
