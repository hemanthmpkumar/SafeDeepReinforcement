import pytest

pytest.importorskip("opendssdirect")

from safe_grid_rl.requested_figure_replots import FIGURES


def test_requested_figure_manifest_has_exact_user_scope():
    assert len(FIGURES) == 48
    requested = {(chapter, number) for chapter, number, *_ in FIGURES}
    assert (2, "2.1") in requested
    assert (2, "2.5") in requested
    assert (4, "4.11") in requested
    assert (4, "4.21") in requested
    assert (5, "5.1") not in requested
