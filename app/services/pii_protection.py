
import re


PATTERNS = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "PHONE": re.compile(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
    ),

    "CARD": re.compile(
        r"\b(?:\d[ -]*?){13,19}\b"
    ),
}


def mask_pii(text: str) -> tuple[str, list[str]]:
    if not isinstance(text, str):
        raise ValueError("Input must be a string.")

    detected_types = []

    for pii_type, pattern in PATTERNS.items():
        if pattern.search(text):
            detected_types.append(pii_type)

            text = pattern.sub(
                f"[{pii_type}]",
                text
            )

    return text, detected_types
