import os, requests
from dotenv import load_dotenv
load_dotenv(override=True)

cid, sec = os.getenv("ASKNEWS_CLIENT_ID"), os.getenv("ASKNEWS_SECRET")

# 1) token
tok = requests.post(
    "https://auth.asknews.app/oauth2/token",
    data={"grant_type":"client_credentials","scope":"news"},
    auth=(cid, sec), timeout=30
)
tok.raise_for_status()
access_token = tok.json()["access_token"]

# 2) simple endpoint
headers = {"Authorization": f"Bearer {access_token}"}
r = requests.get("https://api.asknews.app/v1/news/sources", headers=headers, timeout=30)
print("Status:", r.status_code)
print(r.text[:500])
r.raise_for_status()
print("✅ /v1/news/sources OK")
