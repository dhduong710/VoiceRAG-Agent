"""TV3 M5 joins/lock validation; leaves TV6 validate_data.py unchanged."""
from voicerag.rag.eval_cli import main

if __name__ == "__main__":
    raise SystemExit(main(validate_only=True))
