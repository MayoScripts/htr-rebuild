"""The detector's post-processing on hand-made probability maps; the model itself is not needed."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from htr.page.detect import (  # noqa: E402
    DetectParams,
    TextDetector,
    model_input,
    order_quads,
    pad_quad,
    quads_from_map,
)
from htr.page.read import cut_quad  # noqa: E402


def _map(*cores, value=0.9, shape=(320, 480)):
    m = np.zeros(shape, np.float32)
    for x0, y0, x1, y1 in cores:
        m[y0 : y1 + 1, x0 : x1 + 1] = value
    return m


def test_a_core_grows_back_and_scales_to_the_page():
    (q,) = quads_from_map(_map((100, 100, 300, 120)), (960, 640), DetectParams())
    d = 200 * 20 * 1.4 / (2 * 220)  # area x grow / perimeter
    want = np.array([100 - d, 100 - d, 300 + d, 120 + d]) * 2
    assert np.allclose([*q[0], *q[2]], want, atol=0.1)


def test_faint_and_tiny_marks_are_dropped():
    assert quads_from_map(_map((50, 50, 200, 70), value=0.3), (480, 320), DetectParams()) == []
    assert quads_from_map(_map((50, 50, 51, 51)), (480, 320), DetectParams()) == []


def test_boxes_stay_on_the_page():
    (q,) = quads_from_map(_map((0, 0, 479, 30)), (480, 320), DetectParams())
    assert q.min() >= 0 and q[:, 0].max() <= 480


def test_reading_order_follows_a_tilted_page():
    line = np.array([[0, 0], [400, 40], [396, 80], [-4, 40]], float)
    quads = [line + [0, 60 * k] for k in (2, 0, 1)]
    assert order_quads(quads) == [1, 2, 0]
    assert order_quads([]) == []


def test_padding_follows_the_line_not_the_page():
    q = np.array([[0, 0], [0, 100], [-20, 100], [-20, 0]], float)  # a line running downwards
    p = pad_quad(q, 0.5, 0.1)
    assert np.allclose(p[0], [2, -10]) and np.allclose(p[2], [-22, 110])


def test_cut_quad_returns_the_region_upright():
    page = np.full((100, 200), 255, np.uint8)
    page[40:60, 50:150] = 0
    crop = cut_quad(page, [[50, 40], [150, 40], [150, 60], [50, 60]])
    assert crop.shape == (20, 100) and crop[2:-2, 2:-2].max() == 0


def test_model_input_shape():
    x = model_input(np.zeros((3000, 4000, 3), np.uint8), 960)
    assert x.shape == (1, 3, 704, 960) or x.shape == (1, 3, 736, 960)
    assert x.dtype == np.float32


def test_unknown_detector_is_named():
    pytest.importorskip("onnxruntime")
    with pytest.raises(ValueError, match="v6-small"):
        TextDetector("v7-huge")
