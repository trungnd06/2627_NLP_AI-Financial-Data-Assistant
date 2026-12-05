"""Exact money parsing; never replace absent, malformed or implausible values by zero."""

from decimal import Decimal, InvalidOperation, localcontext
import json


def parse_money(raw_text, multiplier="1", maximum="10000000000000000000"):
    if raw_text is None:
        return None, "missing_value"
    try:
        value = json.loads(raw_text, parse_int=Decimal, parse_float=Decimal)
        if value is None:
            return None, "missing_value"
        if not isinstance(value, Decimal) or not value.is_finite():
            return None, "invalid_numeric_value"
        with localcontext() as ctx:
            ctx.prec = 60
            amount = value * Decimal(str(multiplier))
            if abs(amount) > Decimal(str(maximum)):
                return None, "absolute_value_exceeds_review_threshold"
            if amount != amount.quantize(Decimal("0.000001")):
                return None, "precision_exceeds_six_decimal_places"
        return amount, None
    except (ValueError, TypeError, InvalidOperation):
        return None, "invalid_numeric_value"


def decimal_text(value):
    return None if value is None else format(value, "f")
