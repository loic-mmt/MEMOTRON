import json

import requests

def rewrite_caption(history, message: str, use_when: str)-> str | None:
    max_chars = 48
    system = (
        f"The user sent : {message}"
        "You can use the history of the conversation to gather context."
        "Respond to his message like a friend in a group chat. Use slang if it fits."
        f"Respond as if you were {use_when}."
        f"Keep it to one line, at most {max_chars} characters."
        "DON'T use any @ or emoji or #"
        'Return a JSON object with a "caption" field.\n'
    )
    messages = [
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": message},
    ]

    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json = {
                "model": "qwen2.5:3b-instruct",
                "messages": messages,
                "stream": False,
                "format": {
                    "type": "object",
                    "properties": {"caption": {"type": "string"}},
                    "required": ["caption"],
                },
                "options": {"temperature": 0.3},
            },
            timeout=(3, 60),
        )
        response.raise_for_status()
        caption = json.loads(response.json()["message"]["content"])["caption"]

    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        print(f"Ollama error: {error}")
        return None

    if not isinstance(caption, str):
        return None

    caption = " ".join(caption.split())
    return caption if 0 < len(caption) <= max_chars else None