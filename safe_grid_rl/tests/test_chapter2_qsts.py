import pytest

pytest.importorskip("opendssdirect")

from safe_grid_rl.chapter2_qsts import UNIQUE_CURVES, load_qsts_profiles, write_figure_status


def test_available_profiles_produce_requested_hourly_window():
    profiles = load_qsts_profiles(days=2, start_day=59)

    assert len(profiles.timestamps) == 48
    assert profiles.timestamps[0].strftime("%Y-%m-%d") == "2006-03-01"
    assert profiles.load_multiplier.min() > 0
    assert profiles.load_multiplier.max() <= 1.25
    assert profiles.pv_irradiance.min() >= 0
    assert profiles.pv_irradiance.max() <= 1


def test_reported_unique_droop_curves_are_within_gain_limit():
    assert all(curve.validate() for curve in UNIQUE_CURVES)


def test_figure_catalog_preserves_two_digit_numbers(tmp_path):
    report = write_figure_status(tmp_path)

    assert len(report) == 45
    assert "Figure 1.10" in report["figure"].values
    assert "Figure 2.10" in report["figure"].values
    figure_1_8 = report.loc[report["figure"] == "Figure 1.8"].iloc[0]
    assert figure_1_8["status"] == "table_summary_only"
    figure_2_16 = report.loc[report["figure"] == "Figure 2.16"].iloc[0]
    assert figure_2_16["generated_file"] == "figure_2_16_table_2_5_replot.png"
