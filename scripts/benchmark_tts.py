"""TV5: chạy benchmark TTS trên bộ câu dev/test.

Tương đương ``python -m voicerag.tts benchmark ...``; xem ``docs/tts/README.md``.
"""

import sys

from voicerag.tts.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
