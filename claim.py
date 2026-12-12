"""Turn Donut's CORD-v2 output into a ClaimLens claim record, and check it.

Pure logic, no model: run `python claim.py` to self-test.
"""
import re

TOLERANCE = 0.02  # dollars; rounding slack when line items are compared to the total
# A price must look like money ("85.00", "17,000", "$1,234.50"), not a time or a date.
MONEY = re.compile(r"^\s*[$€£]?\s*-?\d{1,3}(?:[,.]?\d{3})*(?:[.,]\d{2})?\s*$")


def parse_amount(text):
    """'1,234.50' / '17,000' / '$85.00' / '42,50' -> float, or None."""
    if not text:
        return None
    s = re.sub(r"[^\d,.\-]", "", str(text))
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:  # 1,234.50 -> comma is thousands
        s = s.replace(",", "")
    elif "," in s:  # 42,50 is decimal; 17,000 is thousands
        head, _, tail = s.rpartition(",")
        s = f"{head.replace(',', '')}.{tail}" if len(tail) == 2 else s.replace(",", "")
    elif s.count(".") > 1:  # 1.234.500 -> thousands dots
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _first(d, *keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k):
            return d[k]
    return None


def to_claim(cord):
    """Map CORD-v2 JSON (menu / sub_total / total) to claim fields."""
    items, ignored = [], []
    for m in _as_list(cord.get("menu")):
        if not isinstance(m, dict):
            continue
        price = m.get("price")
        if not (isinstance(price, str) and MONEY.match(price)):
            # Header lines (clinic name, address, date) that the retail-trained model mistakes for items.
            ignored.append(m.get("nm") or str(price))
            continue
        items.append({
            "service": m.get("nm") or "",
            "quantity": m["cnt"] if isinstance(m.get("cnt"), str) else "",
            "amount": parse_amount(m.get("price")),
        })
    sub = cord.get("sub_total") or {}
    tot = cord.get("total") or {}
    if isinstance(sub, list):
        sub = sub[0] if sub else {}
    if isinstance(tot, list):
        tot = tot[0] if tot else {}
    return {
        # The public CORD checkpoint has no provider or date fields.
        # Fine-tuning on insurer receipts adds them; the demo says so instead of guessing.
        "provider": None,
        "service_date": None,
        "line_items": items,
        "ignored_lines": ignored,
        "subtotal": parse_amount(_first(sub, "subtotal_price")),
        "tax": parse_amount(_first(sub, "tax_price")),
        "total": parse_amount(_first(tot, "total_price", "creditcardprice", "cashprice")),
        "currency": "CAD",  # ponytail: assumed; a fine-tuned model would read it from the receipt
    }


def check(claim):
    """Rule checks an adjuster would otherwise do by eye. Returns [(name, passed, detail)]."""
    items = claim["line_items"]
    amounts = [i["amount"] for i in items if i["amount"] is not None]
    total = claim["total"]
    out = [
        ("At least one line item", bool(items), f"{len(items)} found"),
        ("Every line item has an amount", bool(items) and len(amounts) == len(items),
         f"{len(amounts)} of {len(items)}"),
        ("Total found", total is not None, f"{total:.2f}" if total is not None else "missing"),
    ]
    if total is not None and amounts:
        s = sum(amounts)
        target = total - (claim["tax"] or 0)
        ok = abs(s - target) <= TOLERANCE or (claim["subtotal"] is not None and abs(s - claim["subtotal"]) <= TOLERANCE)
        out.append(("Line items add up to the total", ok, f"items {s:.2f} vs total{' less tax' if claim['tax'] else ''} {target:.2f}"))
    if total is not None:
        out.append(("Total is positive", total > 0, f"{total:.2f}"))
    return out


if __name__ == "__main__":
    assert parse_amount("17,000") == 17000
    assert parse_amount("$1,234.50") == 1234.50
    assert parse_amount("42,50") == 42.50
    assert parse_amount("85.00") == 85.0
    assert parse_amount("1.234.500") == 1234500
    assert parse_amount("") is None and parse_amount("abc") is None
    assert MONEY.match("17,000") and MONEY.match("$1,234.50") and MONEY.match("85.00")
    assert not MONEY.match("09: 05") and not MONEY.match("2026-11-18")

    cord = {
        "menu": [{"nm": "Consultation", "cnt": "1", "price": "85.00"},
                 {"nm": "Lab panel", "cnt": "1", "price": "42.50"}],
        "sub_total": {"subtotal_price": "127.50"},
        "total": {"total_price": "127.50"},
    }
    c = to_claim(cord)
    assert c["total"] == 127.5 and len(c["line_items"]) == 2
    assert all(ok for _, ok, _ in check(c)), check(c)

    header = to_claim({"menu": [{"nm": "MAPLE CLINIC", "price": {"num": "2026-11-18"}},
                                {"nm": "LAKESHORE", "price": "09: 05"}] + cord["menu"],
                       "total": {"total_price": "127.50"}})
    assert header["ignored_lines"] == ["MAPLE CLINIC", "LAKESHORE"] and len(header["line_items"]) == 2

    single = to_claim({"menu": {"nm": "X", "price": "10.00"}, "total": {"total_price": "99.00"}})
    assert len(single["line_items"]) == 1  # Donut returns a dict, not a list, for one item
    assert not dict((n, ok) for n, ok, _ in check(single))["Line items add up to the total"]

    assert not dict((n, ok) for n, ok, _ in check(to_claim({})))["Total found"]
    print("claim.py: all checks pass")
