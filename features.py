"""
URL feature extraction for phishing detection.
Extracts 20 features from any URL string.
"""
import re
import urllib.parse


SUSPICIOUS_KEYWORDS = [
    "login", "secure", "account", "update", "verify", "bank", "paypal",
    "amazon", "apple", "microsoft", "signin", "password", "confirm",
    "billing", "support", "alert", "urgent", "suspended", "validate",
]


def extract_features(url: str) -> dict:
    parsed = urllib.parse.urlparse(url if "://" in url else "http://" + url)
    domain = parsed.netloc or parsed.path.split("/")[0]
    path   = parsed.path
    url_lower = url.lower()

    return {
        # Length features
        "url_length":           len(url),
        "domain_length":        len(domain),
        "path_length":          len(path),

        # Character counts
        "num_dots":             url.count("."),
        "num_hyphens":          url.count("-"),
        "num_underscores":      url.count("_"),
        "num_slashes":          url.count("/"),
        "num_at":               url.count("@"),
        "num_question":         url.count("?"),
        "num_equals":           url.count("="),
        "num_ampersand":        url.count("&"),
        "num_percent":          url.count("%"),
        "num_digits":           sum(c.isdigit() for c in url),

        # Structural flags
        "has_https":            int(parsed.scheme == "https"),
        "has_ip_address":       int(bool(re.match(
                                    r"^\d{1,3}(\.\d{1,3}){3}$", domain))),
        "num_subdomains":       max(0, len(domain.split(".")) - 2),
        "has_port":             int(":" in domain),
        "has_double_slash":     int("//" in path),

        # Content flags
        "has_suspicious_keyword": int(any(k in url_lower for k in SUSPICIOUS_KEYWORDS)),
        "num_suspicious_keywords": sum(k in url_lower for k in SUSPICIOUS_KEYWORDS),
    }


FEATURE_NAMES = list(extract_features("http://example.com").keys())
