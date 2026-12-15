"""The chat UI renders a safe Markdown subset. The parser is pure JS, so test it with Node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src/voicerag/ui/static"
node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="Node.js is not installed")


def run(expression):
    script = (f'import {{ parseMarkdown, parseInline, stripMarkdown }} from "{(STATIC / "markdown.js").as_uri()}";'
              f"console.log(JSON.stringify({expression}));")
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True,
                            text=True, encoding="utf-8", timeout=30, check=True)
    return json.loads(result.stdout)


def test_bold_italic_and_code_become_tokens():
    assert run('parseInline("a **đậm** và *nghiêng* với `mã`")') == [
        {"t": "text", "v": "a "}, {"t": "b", "v": "đậm"}, {"t": "text", "v": " và "},
        {"t": "i", "v": "nghiêng"}, {"t": "text", "v": " với "}, {"t": "code", "v": "mã"}]


def test_lists_headings_and_paragraphs():
    source = "Mở đầu\\n\\n## Mục\\n1. **Một**: ý\\n2. Hai\\n- a\\n- b"
    blocks = run(f'parseMarkdown("{source}")')
    assert [b["type"] for b in blocks] == ["p", "h", "ol", "ul"]
    assert len(blocks[2]["items"]) == 2 and len(blocks[3]["items"]) == 2


def test_html_stays_text_and_is_never_a_token_type():
    open_tag, close_tag = chr(60), chr(62)
    hostile = f"{open_tag}img src=x onerror=1{close_tag} và {open_tag}b{close_tag}x{open_tag}/b{close_tag}"
    blocks = run(f"parseMarkdown({json.dumps(hostile)})")
    assert blocks[0]["lines"][0] == [{"t": "text", "v": hostile}]


def test_plain_math_asterisks_are_left_alone():
    assert run('parseInline("2 * 3 * 4")') == [{"t": "text", "v": "2 * 3 * 4"}]


def test_strip_markdown_removes_markers_for_captions():
    assert run('stripMarkdown("**Mục 1**: nội dung\\n- ý a")') == "Mục 1: nội dung\ný a"


def test_renderer_never_uses_inner_html():
    assert "innerHTML" not in (STATIC / "markdown.js").read_text(encoding="utf-8")
