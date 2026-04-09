"""
Generates training data and trains a Random Forest phishing classifier.
Saves the model to model.pkl.
"""
import random
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from features import extract_features, FEATURE_NAMES

random.seed(42)
np.random.seed(42)

# ── Legitimate URL templates ──────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com", "youtube.com", "amazon.ca", "github.com", "microsoft.com",
    "apple.com", "linkedin.com", "wikipedia.org", "reddit.com", "twitter.com",
    "netflix.com", "shopify.com", "rbc.com", "td.com", "scotiabank.com",
    "cbc.ca", "globeandmail.com", "canada.ca", "stackoverflow.com", "medium.com",
]
LEGIT_PATHS = [
    "/", "/about", "/contact", "/products", "/services", "/blog",
    "/news", "/home", "/search?q=python", "/user/profile", "/docs",
    "/help/faq", "/shop/electronics", "/careers", "/en/support",
]

# ── Phishing URL templates ────────────────────────────────────────────────
PHISHING_PREFIXES = [
    "secure-", "login-", "account-", "verify-", "update-", "alert-",
    "support-", "confirm-", "banking-", "signin-",
]
PHISHING_DOMAINS = [
    "paypal-secure.net", "amazon-account.info", "microsoft-alert.com",
    "apple-id-verify.net", "rbc-secure-login.com", "td-bank-update.info",
    "netflix-billing.net", "google-account-verify.com",
]
PHISHING_PATHS = [
    "/login.php", "/secure/verify", "/account/update?id=12345",
    "/confirm-identity", "/billing/update", "/signin?redirect=true",
    "/validate-account", "/password-reset?token=abc123",
    "/secure-login&session=xyz", "/update-billing-info",
]
SUSPICIOUS_TLDS = [".xyz", ".top", ".click", ".tk", ".ml", ".ga", ".cf"]


def make_legit_url():
    domain = random.choice(LEGIT_DOMAINS)
    path   = random.choice(LEGIT_PATHS)
    scheme = "https://"
    return f"{scheme}{domain}{path}"


def make_phishing_url():
    style = random.randint(0, 3)
    if style == 0:
        # IP-based
        ip = f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}"
        return f"http://{ip}{random.choice(PHISHING_PATHS)}"
    elif style == 1:
        # Known brand with suspicious domain
        url = f"http://{random.choice(PHISHING_DOMAINS)}{random.choice(PHISHING_PATHS)}"
        return url
    elif style == 2:
        # Prefix + legit brand + suspicious TLD
        brand = random.choice(LEGIT_DOMAINS).split(".")[0]
        tld   = random.choice(SUSPICIOUS_TLDS)
        prefix = random.choice(PHISHING_PREFIXES)
        return f"http://{prefix}{brand}{tld}{random.choice(PHISHING_PATHS)}"
    else:
        # Long subdomain chain
        subs = "-".join(random.choices(["secure","login","verify","account","update"], k=3))
        tld  = random.choice(SUSPICIOUS_TLDS)
        rand = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=8))
        return f"http://{subs}.{rand}{tld}{random.choice(PHISHING_PATHS)}"


# ── Generate dataset ──────────────────────────────────────────────────────
print("Generating dataset...")
urls, labels = [], []

for _ in range(5000):
    urls.append(make_legit_url())
    labels.append(0)  # legit

for _ in range(5000):
    urls.append(make_phishing_url())
    labels.append(1)  # phishing

# Extract features
X = np.array([[v for v in extract_features(u).values()] for u in urls])
y = np.array(labels)

# ── Train ─────────────────────────────────────────────────────────────────
print("Training Random Forest...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred)*100:.1f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

# Feature importance
importances = sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1])
print("Top 10 Features:")
for name, score in importances[:10]:
    print(f"  {name:<30} {score:.4f}")

# ── Save model ────────────────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nModel saved to model.pkl")
