"""Map a predicted intent to the team that owns it and a priority level."""

from __future__ import annotations

HIGH_PRIORITY = {
    "compromised_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "card_payment_not_recognised",
    "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
    "transaction_charged_twice",
    "card_swallowed",
    "terminate_account",
}

TEAM_RULES = [
    ("Fraud & Security", ("compromised", "stolen", "not_recognised", "charged_twice", "passcode")),
    ("Identity & Account", ("verify", "identity", "personal_details", "terminate", "age_limit", "source_of_funds")),
    ("Transfers", ("transfer", "beneficiary", "receiving_money", "direct_debit")),
    ("Top-ups", ("top_up", "topping_up")),
    ("Fees & FX", ("fee", "charge", "exchange", "fiat_currency", "wrong_amount")),
    ("Cards", ("card", "pin", "atm", "contactless", "apple_pay", "visa", "cash", "refund")),
]

DEFAULT_TEAM = "General Support"


def route(intent: str) -> dict[str, str]:
    team = DEFAULT_TEAM
    for name, keywords in TEAM_RULES:
        if any(keyword in intent for keyword in keywords):
            team = name
            break
    priority = "high" if intent in HIGH_PRIORITY else "normal"
    return {"team": team, "priority": priority}
