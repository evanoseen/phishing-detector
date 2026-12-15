"""URL cleanup and the plain language signals shown in the app."""
import re

SUSPICIOUS_KEYWORDS = [
    "login", "secure", "account", "update", "verify", "bank", "paypal",
    "amazon", "apple", "microsoft", "signin", "password", "confirm",
    "billing", "support", "alert", "urgent", "suspended", "validate",
]


def normalize(url: str) -> str:
    """Drop the scheme and www. In the training data they reflect how each
    source was collected, not whether a link is safe."""
    url = re.sub(r"^[a-z][a-z0-9+.]*://", "", url.strip(), flags=re.I)
    url = re.sub(r"^www\.", "", url, flags=re.I).lower()
    return url[:-1] if url.endswith("/") and url.count("/") == 1 else url


def host(url: str) -> str:
    return re.split(r"[/?#:]", normalize(url))[0]


def site(url: str) -> str:
    """Approximate registered domain, used to keep train and test sites apart."""
    h = host(url)
    if re.fullmatch(r"[\d.]+", h):
        return h
    parts = h.split(".")
    n = 3 if len(parts) > 2 and len(parts[-1]) == 2 and len(parts[-2]) <= 3 else 2
    return ".".join(parts[-n:])


def signals(url: str) -> list:
    """Things a person can check for themselves. The model does not use these."""
    h, u = host(url), normalize(url)
    out = []
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", h):
        out.append("Uses a raw IP address instead of a domain name")
    words = [k for k in SUSPICIOUS_KEYWORDS if k in u]
    if words:
        out.append("Contains words often used in phishing: " + ", ".join(words))
    if h.count("-") >= 2:
        out.append("Has several hyphens in the domain")
    if h.count(".") >= 3 and not re.fullmatch(r"[\d.]+", h):
        out.append("Has a long chain of subdomains")
    if "@" in u:
        out.append("Contains an @ symbol, which can hide the real destination")
    if len(u) > 90:
        out.append("Is unusually long")
    return out
