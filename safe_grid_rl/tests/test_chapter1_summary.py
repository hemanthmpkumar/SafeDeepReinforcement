from safe_grid_rl.chapter1_summary import TABLE_1_14, TABLE_1_17, TABLE_1_18


def test_reported_chapter1_metrics_are_loaded():
    assert TABLE_1_14["CSAC"]["profit_kusd"] == 112.34
    assert TABLE_1_14["MILP"]["voltage_violations"] == 0
    assert sum(value >= 0.95 for value in TABLE_1_17["normalized_model_reward"]) == 10
    assert min(item["tae"] for item in TABLE_1_18) == 0.561
