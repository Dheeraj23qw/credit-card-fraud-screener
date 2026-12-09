import pytest

from fraud_screener.predict import InvalidTransactionError, validate_transaction


def test_valid(normal_tx):
    assert validate_transaction(normal_tx)["Amount"] == 42.5


@pytest.mark.parametrize(
    "field,value",
    [
        ("Amount", -1),
        ("Amount", 0),
        ("Hour_of_Day", 24),
        ("Hour_of_Day", -0.5),
        ("Distance_from_Home_KM", -3),
        ("Merchant_Category", "Casino"),
        ("Transaction_Method", "Fax"),
        ("Card_Type", "Unknown"),
        ("Recent_24h_Transactions", -1),
        ("Risk_Score_V1", 999),
        ("Amount", "lots"),
    ],
)
def test_out_of_contract_values_rejected(normal_tx, field, value):
    normal_tx[field] = value
    with pytest.raises(InvalidTransactionError):
        validate_transaction(normal_tx)


@pytest.mark.parametrize("field", ["Risk_Score_V1", "Risk_Score_V2", "Amount", "Card_Type"])
def test_missing_feature_is_rejected_not_invented(normal_tx, field):
    del normal_tx[field]
    with pytest.raises(InvalidTransactionError):
        validate_transaction(normal_tx)


def test_unknown_field_rejected(normal_tx):
    normal_tx["Is_Fraud"] = 0
    with pytest.raises(InvalidTransactionError):
        validate_transaction(normal_tx)
