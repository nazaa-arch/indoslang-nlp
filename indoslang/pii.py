"""Personally Identifiable Information (PII) detection and masking for IndoSlang-NLP.

Complies with ethical NLP research standards and Indonesian UU No. 27 Tahun 2022
(Pelindungan Data Pribadi).
"""

from __future__ import annotations

import re

# Regex for Indonesian Phone Numbers:
# Covers +628xx, (+62) 8xx, 628xx, 08xx, (08xx) with optional spaces/dashes/dots
PHONE_PATTERN = re.compile(
    r"(?:\(\+?62\)\s?|\+?62[\s\-.]?|\(?0)(?=8[1-9])(?:8[1-9]\d{0,2}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{3,5}|\d(?:[\s\-.]?\d){8,12})\b"
)

# Standard Email pattern
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Social media username mention: @username
MENTION_PATTERN = re.compile(
    r"@([A-Za-z0-9_]{1,30})\b"
)

# Indonesian NPWP (Nomor Pokok Wajib Pajak): 15-digit formatted XX.XXX.XXX.X-XXX.XXX
NPWP_PATTERN = re.compile(
    r"\b\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}\b"
)

# Indonesian NIK (Nomor Induk Kependudukan): exactly 16 digits
NIK_PATTERN = re.compile(
    r"\b\d{16}\b"
)

# Card / Bank Account patterns
CARD_PATTERN = re.compile(
    r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{13,19}\b"
)

# Context cues around 16-digit numbers to disambiguate NIK vs card/account numbers
_NIK_CUE_PATTERN = re.compile(
    r"\b(?:nik|ktp|e-?ktp|nomor\s+induk|no\.?\s*induk|no\.?\s*ktp|dukcapil)\b",
    re.IGNORECASE,
)
_CARD_CUE_PATTERN = re.compile(
    r"\b(?:kartu|card|cc|visa|mastercard|debit|kredit|credit|atm|rek|rekening|bayar|no\.?\s*kartu)\b",
    re.IGNORECASE,
)

# Valid Kemendagri province prefixes (first 2 digits of NIK)
_VALID_PROVINCE_CODES: frozenset[int] = frozenset({
    11, 12, 13, 14, 15, 16, 17, 18, 19, 21,
    31, 32, 33, 34, 35, 36,
    51, 52, 53,
    61, 62, 63, 64, 65,
    71, 72, 73, 74, 75, 76,
    81, 82,
    91, 92, 93, 94, 95, 96,
})


def is_valid_nik_structure(digits: str) -> bool:
    """Validate structural format of a 16-digit Indonesian NIK (Kemendagri).

    Format: PPKKCC DDMMYY SSSS
      - PP: valid Kemendagri province code (11..96)
      - DD: birth day 01..31 (male) or 41..71 (female, +40)
      - MM: birth month 01..12
      - SSSS: non-zero serial number (0001..9999)
    """
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 16:
        return False

    prov = int(clean[0:2])
    if prov not in _VALID_PROVINCE_CODES:
        return False

    day = int(clean[6:8])
    month = int(clean[8:10])
    serial = int(clean[12:16])

    valid_day = (1 <= day <= 31) or (41 <= day <= 71)
    valid_month = 1 <= month <= 12
    valid_serial = serial != 0

    return valid_day and valid_month and valid_serial


def luhn_checksum_valid(card_number_str: str) -> bool:
    """Validate a card number string using the Luhn algorithm."""
    digits = [int(c) for c in card_number_str if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        if i % 2 == 1:
            doubled = d * 2
            total += (doubled - 9) if doubled > 9 else doubled
        else:
            total += d
    return total % 10 == 0


class PIIMasker:
    """Masks sensitive personally identifiable information in raw text."""

    def __init__(
        self,
        mask_phone: bool = True,
        mask_email: bool = True,
        mask_user: bool = True,
        mask_id: bool = True,
        mask_account: bool = True,
        mask_npwp: bool = False,
        strict_nik: bool = False,
    ) -> None:
        self.mask_phone = mask_phone
        self.mask_email = mask_email
        self.mask_user = mask_user
        self.mask_id = mask_id
        self.mask_account = mask_account
        self.mask_npwp = mask_npwp
        self.strict_nik = strict_nik

    @staticmethod
    def _window(text: str, start: int, end: int, radius: int = 32) -> str:
        return text[max(0, start - radius) : min(len(text), end + radius)]

    def mask(self, text: str) -> str:
        """Apply PII masking to the input text."""
        if not text:
            return ""

        # 1. Mask Email first (so domain/usernames don't interfere with other patterns)
        if self.mask_email:
            text = EMAIL_PATTERN.sub("<EMAIL>", text)

        # 2. Mask User Mentions
        if self.mask_user:
            text = MENTION_PATTERN.sub("<USER>", text)

        # 3. Mask formatted NPWP tax ID (opt-in)
        if self.mask_npwp:
            text = NPWP_PATTERN.sub("<TAX_ID>", text)

        # 4. Mask Phone Numbers
        if self.mask_phone:
            text = PHONE_PATTERN.sub("<PHONE>", text)

        # 5. Mask Bank/Credit Card Accounts (if Luhn valid)
        # Disambiguate against Indonesian NIK (especially Jawa Timur 35xx passing Luhn)
        if self.mask_account:
            def replace_card(m: re.Match[str]) -> str:
                match_str = m.group(0)
                clean_digits = re.sub(r"\D", "", match_str)
                if len(clean_digits) in (15, 16) and luhn_checksum_valid(clean_digits):
                    if len(clean_digits) == 16 and self.mask_id:
                        ctx = self._window(text, m.start(), m.end())
                        has_nik_cue = bool(_NIK_CUE_PATTERN.search(ctx))
                        has_card_cue = bool(_CARD_CUE_PATTERN.search(ctx))
                        if has_nik_cue and not has_card_cue:
                            return match_str
                        if is_valid_nik_structure(clean_digits) and not has_card_cue:
                            return match_str
                    return "<ACCOUNT>"
                return match_str

            text = CARD_PATTERN.sub(replace_card, text)

        # 6. Mask NIK (16 digits)
        if self.mask_id:
            if self.strict_nik:
                def replace_nik(m: re.Match[str]) -> str:
                    digits = m.group(0)
                    ctx = self._window(text, m.start(), m.end())
                    if _NIK_CUE_PATTERN.search(ctx) or is_valid_nik_structure(digits):
                        return "<ID_NUMBER>"
                    return digits

                text = NIK_PATTERN.sub(replace_nik, text)
            else:
                text = NIK_PATTERN.sub("<ID_NUMBER>", text)

        return text
