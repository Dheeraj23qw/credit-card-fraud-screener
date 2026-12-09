import pytest

from fraud_screener.predict import decide


@pytest.mark.parametrize(
    "prob,expected",
    [
        (0.99, "DECLINE"),
        (0.74, "DECLINE"),
        (0.7399, "STEP_UP"),
        (0.37, "STEP_UP"),
        (0.3699, "APPROVE"),
        (0.0, "APPROVE"),
    ],
)
def test_bands_follow_the_threshold(prob, expected):
    assert decide(prob, 0.74) == expected


def test_no_decline_below_threshold():
    # Regression: fixed 0.70 bands used to DECLINE scores the tuned 0.74 threshold did not flag.
    for p in [x / 1000 for x in range(1000)]:
        assert (decide(p, 0.74) == "DECLINE") == (p >= 0.74)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_invalid_threshold_rejected(bad):
    with pytest.raises(ValueError):
        decide(0.5, bad)
