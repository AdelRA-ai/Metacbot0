import os, requests
from dotenv import load_dotenv

# Charger les variables .env
load_dotenv(override=True)

cid = os.getenv("ASKNEWS_CLIENT_ID")
sec = os.getenv("ASKNEWS_SECRET")

if not (cid and sec):
    raise SystemExit("❌ CID/SECRET manquants dans .env")

print("→ Test OAuth avec AskNews…")
r = requests.post(
    "https://auth.asknews.app/oauth2/token",
    data={"grant_type": "client_credentials", "scope": "news"},
    auth=(cid, sec),
    timeout=30
)

print("Status:", r.status_code)
print("Body:", r.text[:300])  # afficher le début du body

if r.status_code == 200:
    access_token = r.json().get("access_token")
    print("✅ access_token reçu ?", bool(access_token))
else:
    print("❌ Erreur OAuth (vérifie Client ID / Secret).")
