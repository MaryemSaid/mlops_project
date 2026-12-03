
import os
import hmac
import hashlib
import subprocess
import sys

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI()

WEBHOOK_SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")


@app.get("/")
def home():
    return {"message": "GitHub Webhook Receiver is running"}


@app.post("/webhook")
async def github_webhook(request: Request):
    if not WEBHOOK_SECRET:
        raise HTTPException(status_code=500, detail="Webhook secret not configured")

    signature = request.headers.get("X-Hub-Signature-256", "")
    event = request.headers.get("X-GitHub-Event", "")

    body = await request.body()

    expected_signature = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(status_code=403, detail="Invalid signature")

    if event != "push":
        return {"message": "Event ignored"}

    import json
    payload = json.loads(body)

    if payload.get("ref") != "refs/heads/main":
        return {"message": "Branch ignored"}

    env = os.environ.copy()
    env["PREFECT_API_URL"] = "http://127.0.0.1:4200/api"

    subprocess.Popen(
        [sys.executable, "pipeline_prefect.py", "--flow", "all"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env
    )

    return JSONResponse(
        status_code=202,
        content={"message": "Prefect pipeline triggered successfully"}
    )
