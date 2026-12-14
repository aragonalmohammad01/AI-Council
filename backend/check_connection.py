"""Run metadata checks from the repository root with python -m backend.check_connection."""

import argparse
import sys

from .openrouter import OpenRouterClient, OpenRouterError, load_api_key


def main() -> int:
    parser = argparse.ArgumentParser(description="Check OpenRouter without running a model.")
    parser.add_argument("--models", action="store_true", help="Print all public model IDs.")
    args = parser.parse_args()

    try:
        if args.models:
            with OpenRouterClient() as client:
                models = client.list_models()
            print(f"OpenRouter model catalog: {len(models)} models")
            for model in sorted(models, key=lambda model: model["id"]):
                print(model["id"])
        else:
            with OpenRouterClient(load_api_key()) as client:
                client.check_key()
            print("OpenRouter API key verified.")
    except OpenRouterError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Could not read the local configuration.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
