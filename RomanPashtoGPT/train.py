"""Train the small character-level Roman Pashto GPT on all local Excel files.

Thin entrypoint for ``python train.py``; implementation lives in the
``pashto_gpt`` package.
"""

from pashto_gpt.training import main

if __name__ == "__main__":
    main()
