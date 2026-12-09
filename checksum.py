"""Israeli identity checksum. The caller decides which lengths are legal."""

from __future__ import annotations


def israeli_id_checksum(digits: str) -> bool:
    """Weighted sum of digits. A 9-digit identity number passes when the total divides by 10."""
    total = 0
    for index, char in enumerate(digits):
        product = int(char) * (1 if index % 2 == 0 else 2)
        if product > 9:
            product = product // 10 + product % 10
        total += product
    return total % 10 == 0
