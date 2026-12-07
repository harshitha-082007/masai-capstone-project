
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05

MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the mock or live chat API.
    Retry rate-limited requests up to three times.
    Return generated text when the request succeeds.
    """

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        url = os.getenv(
            "LLM_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        post_function = requests.post

    else:
        url = mock_llm.URL

        headers = {
            "Authorization": "Bearer offline-test-key",
            "Content-Type": "application/json"
        }

        post_function = mock_llm.post

    for attempt in range(4):
        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Note: Response was cut short because of max_tokens.")

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue

            raise RuntimeError(
                "Rate limit exceeded after 3 retries."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"API request failed: HTTP {response.status_code} - "
                f"{response.json()}"
            )

        raise RuntimeError(
            f"Unexpected API error: HTTP {response.status_code}"
        )

    raise RuntimeError("API request failed.")
