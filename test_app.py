"""Run with python -m unittest test_app. No live provider credentials required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pymupdf

import ingest
import rag


class GroundingTests(unittest.TestCase):
    def ask(self, replies):
        collection = Mock()
        collection.count.return_value = 1
        collection.query.return_value = {
            "documents": [["Revenue from operations was 100 crore in FY 2026."]],
            "metadatas": [[{"page": 4}]]}
        with patch.object(rag, "vector_tools", return_value=(None, Mock(), None)), \
             patch.object(rag, "index_report", return_value=collection), \
             patch.object(rag, "model_json", return_value=replies[0]), \
             patch.object(rag, "model_tokens", return_value=(t for t in (
                 ["SUPPORTED\n", "100 crore", " in FY 2026"] if len(replies)>1 and replies[1]["supported"] else ["UNSUPPORTED"]))):
            return rag.answer("What was revenue?", [Path("Report.pdf")], "LM Studio",
                              "local", "", lambda msg: None)

    def test_exact_quote_uses_real_page(self):
        rows = self.ask([{"ids":[0]}, {"supported":True}])
        self.assertEqual((rows[0]["page"], rows[0]["report"]), (4, "Report.pdf"))

    def test_refusals(self):
        for draft in [{"ids":[]}, {"ids":[99]}, {"ids":[True]}, {"ids":"unexpected"}]:
            self.assertEqual(self.ask([draft]), [])
        self.assertEqual(self.ask([{"ids":[0]}, {"supported":False}]), [])

    def test_frontend_receives_tokens_before_completion(self):
        visible = []
        def provider():
            yield "SUP"
            self.assertEqual(visible, [])
            yield "PORTED\nAnnual"
            self.assertEqual(visible, ["Annual"])
            yield " revenue"
            self.assertEqual(visible, ["Annual", " revenue"])
        self.assertTrue(rag.verified_stream(provider(), "Annual revenue", visible.append))
        visible.clear()
        self.assertFalse(rag.verified_stream(["UNSUPPORTED\ninvented"], "Annual revenue", visible.append))
        self.assertEqual(visible, [])

    def test_both_provider_interfaces(self):
        for provider in ["Groq", "LM Studio"]:
            with patch("rag.requests.post") as post:
                response = post.return_value.__enter__.return_value
                response.iter_lines.return_value = [
                    b'data: {"choices":[{"delta":{"content":"{"}}]}',
                    b'data: {"choices":[{"delta":{"content":"}"}}]}',
                    b'data: [DONE]']
                self.assertEqual(rag.model_json(provider, "model", "key", "instruction", {}), {})
                self.assertTrue(post.call_args.kwargs["stream"])
                if provider == "LM Studio":
                    self.assertEqual(post.call_args.args[0], rag.LM_URL+"/v1/chat/completions")
                url = post.call_args.args[0]
                self.assertEqual("api.groq.com" in url, provider == "Groq")
                self.assertEqual("Authorization" in post.call_args.kwargs["headers"], provider == "Groq")


class UploadTests(unittest.TestCase):
    def test_content_deduplication(self):
        with TemporaryDirectory() as folder, patch.object(ingest, "UPLOADS", Path(folder)/"uploads"), \
             patch.object(ingest, "REPORTS", Path(folder)/"sources"):
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((50,50), "Revenue disclosure")
                data = pdf.tobytes()
                a = ingest.save_upload("Report.pdf", data)
                self.assertEqual(a, ingest.save_upload("Renamed.pdf", data))
                page.insert_text((50,80), "New fiscal year")
                b = ingest.save_upload("Report.pdf", pdf.tobytes())
                self.assertNotEqual(a, b)
                self.assertEqual(len(ingest.library()), 2)

    def test_corrupt_pdf(self):
        with self.assertRaises((RuntimeError, ValueError)):
            ingest.save_upload("broken.pdf", b"not a pdf")


if __name__ == "__main__":
    unittest.main()
