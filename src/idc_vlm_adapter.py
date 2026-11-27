"""JSON stdin/stdout adapter for a user-configured multimodal chat server."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


def image_block(path):
    with Image.open(path) as im:
        buffer = io.BytesIO()
        ImageOps.exif_transpose(im).convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def build_payload(request, model):
    content = [{"type": "text", "text": request["instruction"] + " Return a JSON object only, with no Markdown."}]
    for index, path in enumerate(request["reference_images"], 1):
        content.extend([{"type": "text", "text": f"Normal reference {index}:"}, image_block(path)])
    for label, key in (("Normal source before editing:", "source_image"), ("Query to describe:", "query_image")):
        content.extend([{"type": "text", "text": label}, image_block(request[key])])
    if "caption" in request:
        content.append({"type": "text", "text": "Proposed caption to verify: " + json.dumps(request["caption"])})
    return dict(model=model, messages=[{"role": "user", "content": content}],
                temperature=0, max_tokens=1024)


def parse_response(envelope, identity):
    choice = envelope["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete model response")
    raw = choice["message"]["content"].strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw = raw[7:-3].strip()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the vision model")
    # Identity is operator-supplied, never trusted to model self-reporting.
    value["annotator"] = identity
    value["reviewer"] = identity
    value["response_metadata"] = {key: envelope.get(key) for key in ("id", "model", "usage")}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    # Explicit server URL, model and revision required; no implicit cloud endpoint.
    for key in ("base_url", "model", "revision"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError("Missing adapter config: " + key)
    request = json.load(sys.stdin)
    headers = {"Content-Type": "application/json"}
    if config.get("api_key_env"):
        headers["Authorization"] = "Bearer " + os.environ[config["api_key_env"]]
    payload = build_payload(request, config["model"])
    call = Request(config["base_url"].rstrip("/") + "/chat/completions",
                   data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urlopen(call, timeout=config.get("timeout", 240)) as response:
        envelope = json.load(response)
    identity = config["model"] + "@" + config["revision"]
    result = parse_response(envelope, identity)
    result["adapter_config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
