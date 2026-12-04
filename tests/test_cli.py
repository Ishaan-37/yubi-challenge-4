import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from src.cli import main as cli_main
from src.models import Verdict
from src.storage import AuditStorage


class TestCliIngest(unittest.TestCase):
    def test_cli_ingests_sample_jsonl_and_handles_malformed_lines(self) -> None:
        sample_path = Path(__file__).parent / "data" / "sample_calls.jsonl"
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "out.db"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--input", str(sample_path), "--db", str(db_path)])
            self.assertEqual(rc, 0)
            output = buf.getvalue()
            self.assertIn("Audited 5 calls", output)
            self.assertIn("PASS=1", output)
            self.assertIn("FAIL=1", output)
            self.assertIn("ESCALATE=3", output)

            store = AuditStorage(str(db_path))
            try:
                self.assertEqual(store.count(), 5)
                self.assertEqual(store.get_record("sample-clean-1").verdict, Verdict.PASS)  # type: ignore[union-attr]
                self.assertEqual(store.get_record("sample-fail-1").verdict, Verdict.FAIL)  # type: ignore[union-attr]
                self.assertEqual(store.get_record("sample-unknown-1").verdict, Verdict.ESCALATE)  # type: ignore[union-attr]
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
