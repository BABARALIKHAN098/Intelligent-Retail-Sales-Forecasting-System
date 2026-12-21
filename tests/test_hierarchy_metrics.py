from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from src.retail_forecasting.components.hierarchy_metrics import Hierarchy


def score(series, predictions, prices, batch_size=2):
    h = Hierarchy(BytesIO(), 2)
    sales = np.asarray(series)
    test = pd.DataFrame({
        "store_id": "S", "cat_id": "C", "state_id": "CA", "dept_id": "D",
        "item_id": np.repeat(["a", "b"][:len(sales)], 2),
        "lag_28": sales[:, -4:-2].ravel(), "price_lag_28": prices,
        "price_missing_flag": np.isnan(prices).astype(int),
    })
    for start in range(0, len(sales), batch_size):
        end = start + batch_size
        h.add(sales[start:end], test.iloc[start*2:end*2], np.asarray(predictions[start:end]))
    return h.report()


def test_hierarchy_cancellation_weights_and_scale():
    # Unit scales after dropping leading zeros. The pre-test revenue split is 1:3.
    series = [[0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 4]]
    pred = [[5, 5], [3, 3]]
    result = score(series, pred, [1, 1, 3, 3])
    assert result == score(series, pred, [1, 1, 3, 3], 1)
    assert len(result["levels"]) == 12
    assert all(level["revenue"] == 20 for level in result["levels"])
    assert result["model"] == pytest.approx(3 / 12)
    assert result["baseline"] == pytest.approx(np.sqrt(2.5))
    # Holdout changes cannot affect the weights or historic scale.
    series[1][-2:] = [6, 6]
    changed = score(series, pred, [1, 1, 3, 3])
    assert changed["levels"][-1]["model"] == pytest.approx(2.5)
    assert changed["levels"][-1]["revenue"] == 20


@pytest.mark.parametrize("row,prices,reason", [
    ([1, 2, 3, 4, 5], [np.nan, 2], "missing_or_invalid_price"),
    ([0, 0, 0, 1, 1], [np.nan, np.nan], "zero_level_revenue"),
    ([1, 1, 1, 1, 1], [1, 1], "undefined_scale"),
])
def test_undefined_hierarchy(row, prices, reason):
    assert score([row], [[1, 1]], prices) == {"reason": reason}
