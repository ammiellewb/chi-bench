"""PDF reading in the openai-agents ``local-fs-read`` tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chi_bench.experiment.agents import openai_agents_runner as runner
from chi_bench.experiment.agents.openai_agents_local_tools import build_local_tools


def _pdf_bytes(pages: list[str]) -> bytes:
    """A minimal valid PDF with one Helvetica text line per page."""
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (
            f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] "
            f"/Count {len(pages)} >>"
        ).encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for page_id, text in zip(page_ids, pages, strict=True):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        ).encode()
        objects[page_id + 1] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )
    # The binary comment line real producers write is what defeats a UTF-8 reader.
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for number in range(1, size):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _fs_read(tmp_path: Path, **kwargs):
    tools = {t.name: t for t in build_local_tools(tmp_path / "logs", **kwargs)}
    return tools["local-fs-read"]


async def _call(tool, **params) -> str:
    return await tool.on_invoke_tool(None, json.dumps(params))


@pytest.fixture
def chart(tmp_path: Path) -> Path:
    path = tmp_path / "02_office-note.pdf"
    path.write_bytes(_pdf_bytes(["Chief complaint: toe stiffness", "Plan: cheilectomy"]))
    return path


@pytest.mark.asyncio
async def test_pdf_returns_every_page_under_markers(tmp_path: Path, chart: Path) -> None:
    out = await _call(_fs_read(tmp_path), path=str(chart))

    assert out.startswith(f"PDF file read: {chart} (")
    assert "2 pages" in out.splitlines()[0]
    assert "--- Page 1 of 2 ---\nChief complaint: toe stiffness" in out
    assert "--- Page 2 of 2 ---\nPlan: cheilectomy" in out


@pytest.mark.asyncio
async def test_ligature_glyphs_are_expanded(tmp_path: Path, monkeypatch) -> None:
    # Chromium-rendered chart notes encode "Office" and "stiffness" with ligature glyphs.
    import pypdf

    class _Page:
        def extract_text(self) -> str:
            return "O\ufb03ce visit, sti\ufb00ness"

    class _Reader:
        def __init__(self, _path: str) -> None:
            self.pages = [_Page()]

    monkeypatch.setattr(pypdf, "PdfReader", _Reader)
    path = tmp_path / "note.pdf"
    path.write_bytes(b"%PDF-1.4\n")
    out = await _call(_fs_read(tmp_path), path=str(path))
    assert "--- Page 1 of 1 ---\nOffice visit, stiffness" in out


@pytest.mark.asyncio
async def test_pages_selects_a_range_and_rejects_bad_ranges(tmp_path: Path, chart: Path) -> None:
    tool = _fs_read(tmp_path)

    second = await _call(tool, path=str(chart), pages="2")
    assert "pages 2-2 of 2" in second.splitlines()[0]
    assert "Plan: cheilectomy" in second and "Chief complaint" not in second

    # An upper bound past the end is clamped, as a reader paging forward expects.
    clamped = await _call(tool, path=str(chart), pages="2-9")
    assert "pages 2-2 of 2" in clamped.splitlines()[0]

    assert (await _call(tool, path=str(chart), pages="3")).startswith("ERROR: pages '3'")
    assert (await _call(tool, path=str(chart), pages="2-1")).startswith("ERROR: pages '2-1'")
    assert (await _call(tool, path=str(chart), pages="all")).startswith("ERROR: invalid pages")


@pytest.mark.asyncio
async def test_line_slicing_applies_to_extracted_text(tmp_path: Path, chart: Path) -> None:
    out = await _call(_fs_read(tmp_path), path=str(chart), offset=3, limit=2)
    assert out == "--- Page 1 of 2 ---\nChief complaint: toe stiffness\n"


@pytest.mark.asyncio
async def test_oversize_pdf_spills_and_says_how_to_page(
    tmp_path: Path, chart: Path, monkeypatch
) -> None:
    monkeypatch.setattr(runner, "MAX_SINGLE_TOOL_RETURN_CHARS", 60)
    out = await _call(_fs_read(tmp_path), path=str(chart))

    assert "[Tool output truncated: showing 60 of" in out
    assert out.endswith(
        f'call local-fs-read on {chart} again with pages (for example "2-3") '
        "or with offset and limit (lines of the extracted text)."
    )
    spilled = list((tmp_path / "logs" / "overlong_tool_outputs").iterdir())
    assert len(spilled) == 1 and "Plan: cheilectomy" in spilled[0].read_text()


@pytest.mark.asyncio
async def test_detection_uses_content_not_extension(tmp_path: Path) -> None:
    tool = _fs_read(tmp_path)
    fake = tmp_path / "notes.pdf"
    fake.write_text("plain text despite the name\n", encoding="utf-8")
    real = tmp_path / "attachment.bin"
    real.write_bytes(_pdf_bytes(["Radiology impression"]))

    assert await _call(tool, path=str(fake)) == "plain text despite the name\n"
    assert "Radiology impression" in await _call(tool, path=str(real))


@pytest.mark.asyncio
async def test_unreadable_pdf_returns_an_error_result(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nthis is not a pdf body")
    out = await _call(_fs_read(tmp_path), path=str(broken))
    assert out.startswith(f"ERROR: cannot extract text from PDF {broken}:")


@pytest.mark.asyncio
async def test_missing_file_is_reported_before_pdf_detection(tmp_path: Path) -> None:
    out = await _call(_fs_read(tmp_path), path=str(tmp_path / "absent.pdf"))
    assert out == f"ERROR: file not found: {tmp_path / 'absent.pdf'}"


@pytest.mark.asyncio
async def test_disabled_restores_the_utf8_only_baseline(tmp_path: Path, chart: Path) -> None:
    tool = _fs_read(tmp_path, read_pdf_text=False)

    assert "pages" not in tool.params_json_schema["properties"]
    assert tool.description.startswith("Read a UTF-8 text file. Optionally")
    assert (await _call(tool, path=str(chart))).startswith(f"ERROR: cannot decode {chart} as UTF-8")
