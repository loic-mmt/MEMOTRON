import argparse
import sys
import joblib

from pathlib import Path
from collections import deque
from time import time_ns

from src.catalog import load_catalog
from src.ollama_client import rewrite_caption
from src.render import render_meme
from src.tokenizer import tokenize


def read_messages(first_message):
    # Keep the existing one-shot command when a message is supplied.
    if first_message is not None:
        yield first_message
        return

    while True:
        try:
            yield input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message", nargs="?")
    args = parser.parse_args()

    # Load the model and catalog once per session.
    root = Path(__file__).resolve().parent
    vectorizer, classifier = joblib.load(root / "models" / "reaction.joblib")
    catalog_path = root / "memes" / "metadata.jsonl"
    catalog = load_catalog(catalog_path)
    by_reaction = {entry["reaction"]: entry for entry in catalog.values()}

    # Three exchanges, each with a user message and an assistant reply.
    history = deque(maxlen=6)

    for raw in read_messages(args.message):
        message = raw.strip()
        if not message:
            continue
        if message == "/quit":
            break
        if message == "/reset":
            history.clear()
            continue

        text_to_classify = message

        # use the previous user message for short follow-ups
        if history and len(tokenize(message)) <= 10:
            # history[-2]: last message
            # history[-1]: memotron's response
            previous_message = history[-2]["content"]
            text_to_classify = f"{previous_message} {message}"
        features = vectorizer.transform([text_to_classify])
        reaction = classifier.predict(features)[0] if features.any() else "uncertain"
        meme = by_reaction[reaction]

        caption = rewrite_caption(history, message, meme["use_when"])
        if caption is None:
            print("Ollama unavailable or caption invalid.", file=sys.stderr)
            continue

        image_path = catalog_path.parent / meme["file"]
        output_path = root / "output" / f"meme_{time_ns()}.png"
        render_meme(image_path, caption, output_path)

        # Remember only exchanges that produced a reply.
        history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": caption},
        ])

if __name__ == "__main__":
    main()
