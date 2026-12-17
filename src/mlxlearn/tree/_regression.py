"""Standalone squared-error decision tree regression for Apple Silicon."""

from ..ensemble._forest_regression import _ForestRegressionTree


class DecisionTreeRegressor(_ForestRegressionTree):
    """Squared-error regression tree with native CPU training and prediction.

    Supports dense features with missing values, finite sparse features,
    sample weights, and single- or multi-output targets.
    """
