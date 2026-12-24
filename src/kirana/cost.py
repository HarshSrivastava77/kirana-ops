from decimal import Decimal

from kirana.config import get_settings
from kirana.domain.tax import money
from kirana.llm import Usage


def cost_inr(usage: Usage) -> Decimal:
    price = get_settings().llm_prices_inr_per_million.get(usage.model)
    if price is None:
        return money(0)
    return money(
        (
            Decimal(usage.prompt_tokens) * price.input
            + Decimal(usage.completion_tokens) * price.output
        )
        / Decimal(1000000)
    )
