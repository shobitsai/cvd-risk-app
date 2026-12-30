"""Thin Gemini wrapper. The key lives only on the server, never in the browser."""
import json
import os
import time

TIMEOUT_MS = 30_000


def available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def explain(e: Exception) -> str:
    s = str(e)
    if "429" in s:
        return "Gemini's usage limit was reached."
    if "API key" in s or "401" in s or "403" in s:
        return "Gemini rejected the API key."
    return "Gemini could not be reached or gave an unusable answer."


def ask_json(parts: list) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip(),
                          http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    contents = [types.Part.from_bytes(data=p[0], mime_type=p[1]) if isinstance(p, tuple) else p for p in parts]
    for attempt in range(3):
        try:
            r = client.models.generate_content(
                model=os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite", contents=contents,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
            data = json.loads(r.text)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data
        except Exception as e:
            if attempt == 2 or not any(t in str(e) for t in ("503", "UNAVAILABLE", "overloaded")):
                raise
            time.sleep(1.5 * (attempt + 1))
