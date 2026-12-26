"""CLI: python translate.py --text "How are you?" --method beam"""
import argparse
import sys

from translation import config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate English to Urdu")
    parser.add_argument("--text", required=True)
    parser.add_argument("--method", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=config.BEAM_WIDTH)
    args = parser.parse_args()
    # Windows consoles may not use UTF-8 by default.
    sys.stdout.reconfigure(encoding="utf-8")
    from translation.inference import translate_english_to_urdu
    try:
        print(translate_english_to_urdu(args.text, args.method, args.beam_width))
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
