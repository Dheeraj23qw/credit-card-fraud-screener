import pandas as pd

from fraud_screener.preprocessor import FraudFeatureEngineer, is_night_hour


def test_engineered_flags():
    df = pd.DataFrame(
        [
            {
                "Hour_of_Day": 23.0,
                "Distance_from_Home_KM": 100.0,
                "Amount": 0.0,
                "Recent_24h_Transactions": 5,
                "Merchant_Category": "Electronics",
            },
            {
                "Hour_of_Day": 12.0,
                "Distance_from_Home_KM": 99.9,
                "Amount": 99.0,
                "Recent_24h_Transactions": 4,
                "Merchant_Category": "Grocery",
            },
        ]
    )
    out = FraudFeatureEngineer().transform(df)
    assert out["Is_Night_Transaction"].tolist() == [1, 0]
    assert out["Is_High_Distance"].tolist() == [1, 0]
    assert out["High_Velocity_Flag"].tolist() == [1, 0]
    assert out["High_Risk_Category"].tolist() == [1, 0]
    assert out["Amount_Log"].iloc[0] == 0.0


def test_transform_does_not_mutate_input():
    df = pd.DataFrame(
        [{"Hour_of_Day": 1.0, "Distance_from_Home_KM": 1.0, "Amount": 1.0, "Recent_24h_Transactions": 0, "Merchant_Category": "Dining"}]
    )
    before = df.copy()
    FraudFeatureEngineer().transform(df)
    pd.testing.assert_frame_equal(df, before)


def test_night_window_edges():
    assert is_night_hour(5.0) and is_night_hour(23.0) and is_night_hour(0.0)
    assert not is_night_hour(5.1) and not is_night_hour(22.9)
