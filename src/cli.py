from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.models import CallTranscript, Turn, Verdict
from src.pipeline import AuditPipeline
from src.storage import AuditStorage


def _parse_jsonl_line(line: str, line_num: int) -> object:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return {"malformed_line": line_num, "raw": line[:120]}

    if not isinstance(payload, dict):
        return {"malformed_line": line_num, "raw": repr(payload)[:120]}

    call_id = payload.get("call_id")
    raw_turns = payload.get("turns")
    if not isinstance(call_id, str) or not call_id.strip() or not isinstance(raw_turns, list):
        return {"call_id": call_id if isinstance(call_id, str) and call_id else f"malformed-line-{line_num}", "bad": True}

    turns: list[Turn] = []
    for item in raw_turns:
        if not isinstance(item, dict):
            return CallTranscript(call_id=call_id, turns=())
        speaker = item.get("speaker")
        text = item.get("text")
        if not isinstance(speaker, str) or not isinstance(text, str):
            return CallTranscript(call_id=call_id, turns=())
        turns.append(Turn(speaker=speaker, text=text))
    return CallTranscript(call_id=call_id, turns=tuple(turns))


def load_jsonl_transcripts(input_path: Path) -> list[object]:
    """Load transcripts from a JSONL file, converting malformed lines into ESCALATE inputs."""
    items: list[object] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_num, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            items.append(_parse_jsonl_line(stripped, line_num))
    return items


async def ingest_file(input_path: Path, db_path: Path) -> dict[str, int]:
    """Audit all JSONL transcripts into SQLite and return verdict counts."""
    items = load_jsonl_transcripts(input_path)
    storage = AuditStorage(str(db_path))
    try:
        pipeline = AuditPipeline(storage=storage)
        records = await pipeline.process(items)
    finally:
        storage.close()

    counts = {v.value: 0 for v in Verdict}
    for rec in records:
        counts[rec.verdict.value] += 1
    counts["total"] = len(records)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit voice agent transcripts from a JSONL file.")
    parser.add_argument("--input", required=True, help="Path to input JSONL transcripts file.")
    parser.add_argument("--db", required=True, help="Path to output SQLite database.")
    args = parser.parse_args(argv)

    counts = asyncio.run(ingest_file(Path(args.input), Path(args.db)))
    print(
        f"Audited {counts['total']} calls -> "
        f"PASS={counts['PASS']} FAIL={counts['FAIL']} ESCALATE={counts['ESCALATE']} | db={args.db}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
