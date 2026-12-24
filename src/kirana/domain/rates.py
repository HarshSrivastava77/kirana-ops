import csv
import re
from decimal import Decimal
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class GstRate(BaseModel):
    model_config = ConfigDict(frozen=True)

    hsn: str = Field(pattern=r"^[0-9]{4}$")
    description: str
    rate: Decimal = Field(ge=0, allow_inf_nan=False)
    unit: str
    source: str


@cache
def load_rates() -> tuple[GstRate, ...]:
    path = Path(__file__).resolve().parents[3] / "data" / "gst_rates.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return tuple(
            GstRate(
                hsn=row["hsn"],
                description=row["description"],
                rate=Decimal(row["gst_rate"]),
                unit=row["unit"],
                source=row["source"],
            )
            for row in csv.DictReader(handle)
        )


def rate_for_hsn(hsn: str) -> GstRate | None:
    matches = [row for row in load_rates() if hsn.startswith(row.hsn)]
    return max(matches, key=lambda row: len(row.hsn), default=None)


def search_rates(query: str) -> list[GstRate]:
    words = re.findall(r"\w+", query)
    if not words:
        return []
    patterns = [re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE) for word in words]
    return [
        row for row in load_rates() if all(pattern.search(row.description) for pattern in patterns)
    ][:5]
