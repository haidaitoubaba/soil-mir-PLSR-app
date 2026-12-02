import numpy as np
import pandas as pd
import pytest

from soil_mir.plotting import (
    measured_vs_predicted_figure,
    residual_distribution_figure,
    residual_figure,
    selected_rank_path,
)


@pytest.mark.parametrize("name, window, trial", [("SNV", None, 1), ("1st Derivative", 9, 2)])
def test_selected_rank_curve_handles_windowed_and_unfiltered_winners(name, window, trial):
    data = pd.DataFrame([
        (method, points, candidate, rank, 0.1 * rank, "Success")
        for method, points, candidate in (("SNV", None, 1), ("1st Derivative", 9, 2),
                                          ("1st Derivative", 17, 3))
        for rank in (2, 1)
    ], columns=["Preprocessing", "Smoothing points", "Trial", "Rank", "RMSECV", "Status"])
    path = selected_rank_path(data, {"Preprocessing": name, "Smoothing points": window,
                                     "Trial": trial})
    assert path.Rank.tolist() == [1, 2] and path.RMSECV.tolist() == [0.1, 0.2]


def test_measured_vs_predicted_plot_has_one_to_one_line_and_equal_limits():
    measured = np.array(
        [1.0, 2.0, 3.0]
    )
    predicted = np.array(
        [1.2, 1.8, 3.4]
    )

    fig = measured_vs_predicted_figure(
        measured,
        predicted,
        title="Validation",
    )
    ax = fig.axes[0]

    assert len(ax.collections) == 1
    assert len(ax.lines) == 1

    line = ax.lines[0]
    np.testing.assert_allclose(
        line.get_xdata(),
        line.get_ydata(),
    )
    assert line.get_label() == "1:1 line"

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    np.testing.assert_allclose(
        xlim,
        ylim,
    )
    assert ax.get_aspect() == pytest.approx(1.0)


def test_measured_vs_predicted_plot_rejects_invalid_data():
    with pytest.raises(
        ValueError,
        match="same shape",
    ):
        measured_vs_predicted_figure(
            [1.0, 2.0],
            [1.0],
        )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        measured_vs_predicted_figure(
            [1.0, np.nan],
            [1.0, 2.0],
        )



def test_residual_plot_has_zero_reference_line():
    fig = residual_figure(
        [1.0, 2.0, 3.0],
        [0.2, -0.1, 0.0],
    )
    ax = fig.axes[0]

    assert len(ax.collections) == 1
    assert len(ax.lines) == 1
    line = ax.lines[0]
    np.testing.assert_allclose(
        line.get_ydata(),
        [0.0, 0.0],
    )
    assert (
        line.get_label()
        == "Zero residual"
    )


def test_residual_distribution_has_zero_reference_line():
    fig = residual_distribution_figure(
        [0.2, -0.1, 0.0, 0.3]
    )
    ax = fig.axes[0]

    assert len(ax.patches) > 0
    assert len(ax.lines) == 1
    line = ax.lines[0]
    np.testing.assert_allclose(
        line.get_xdata(),
        [0.0, 0.0],
    )
