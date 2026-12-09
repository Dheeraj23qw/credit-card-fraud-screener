"""Input contract for one transaction. Every model feature is required and range-checked:
the service never invents a missing value."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MerchantCategory = Literal[
    "Grocery",
    "Online Retail",
    "Dining",
    "Travel & Airlines",
    "Electronics",
    "Gas Station",
    "Luxury Goods",
    "ATM Withdrawal",
]
TransactionMethod = Literal["In-Person Chip", "Online POS", "Contactless Tap", "ATM Cash"]
CardType = Literal["Visa", "Mastercard", "Amex", "Discover"]

FEATURE_COLUMNS = [
    "Amount",
    "Hour_of_Day",
    "Distance_from_Home_KM",
    "Merchant_Category",
    "Transaction_Method",
    "Card_Type",
    "Recent_24h_Transactions",
    "Risk_Score_V1",
    "Risk_Score_V2",
]


class Transaction(BaseModel):
    """One card transaction, in the training data's column names."""

    model_config = ConfigDict(extra="forbid")

    Amount: float = Field(gt=0, le=1_000_000, description="Transaction amount in USD")
    Hour_of_Day: float = Field(ge=0, lt=24, description="Local hour, 0-23.9")
    Distance_from_Home_KM: float = Field(ge=0, le=25_000)
    Merchant_Category: MerchantCategory
    Transaction_Method: TransactionMethod
    Card_Type: CardType
    Recent_24h_Transactions: int = Field(ge=0, le=10_000)
    Risk_Score_V1: float = Field(ge=-50, le=50, description="Anonymized latent risk component")
    Risk_Score_V2: float = Field(ge=-50, le=50, description="Anonymized latent risk component")
