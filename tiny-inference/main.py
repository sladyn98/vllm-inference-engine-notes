"""
Thin entry point: delegates to CLI.
Run from repo root: python tiny-inference/main.py [--prompt "..." --max-new-tokens 20]
Or: python tiny-inference/cli.py
"""
from cli import main

if __name__ == "__main__":
    main()
