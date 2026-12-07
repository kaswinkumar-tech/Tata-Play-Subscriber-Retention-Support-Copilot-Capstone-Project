import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05  # Small delay so tests run fast; increase to 1.0 for live APIs

def call_llm(messages, temperature=0.0, max_tokens=250):
    """Send chat messages to the offline mock_llm (default) or a live OpenAI-compatible API."""
    api_key = os.environ.get("LLM_API_KEY", "mock-key")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    live_url = os.environ.get("LLM_BASE_URL", "").strip()
    url= live_url if live_url else "https://mock.local"

    for attempt in range(4):  # 1 initial try + up to 3 retries on 429
        if live_url:
            resp = requests.post(live_url, headers=headers, json=payload, timeout=30)
        else:
            resp = mock_llm.post("https://mock.local", headers=headers, json=payload)

        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        if resp.status_code == 429:
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError("Rate limit (429) persisted after 3 retries.")

        if resp.status_code in (401, 404):
            raise RuntimeError(f"LLM API error {resp.status_code}: check endpoint or API key.")

        raise RuntimeError(f"Unexpected status code: {resp.status_code}")