import pytest


@pytest.fixture
def risky_tx():
    return {
        "Amount": 2450.0,
        "Hour_of_Day": 3.5,
        "Distance_from_Home_KM": 850.0,
        "Merchant_Category": "Online Retail",
        "Transaction_Method": "Online POS",
        "Card_Type": "Visa",
        "Recent_24h_Transactions": 9,
        "Risk_Score_V1": -3.2,
        "Risk_Score_V2": 3.8,
    }


@pytest.fixture
def normal_tx():
    return {
        "Amount": 42.5,
        "Hour_of_Day": 13.0,
        "Distance_from_Home_KM": 3.2,
        "Merchant_Category": "Grocery",
        "Transaction_Method": "In-Person Chip",
        "Card_Type": "Mastercard",
        "Recent_24h_Transactions": 1,
        "Risk_Score_V1": 0.2,
        "Risk_Score_V2": -0.3,
    }
