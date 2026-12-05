"""The file/log adapter must not depend on the workload's category label."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from edgepte.runtime.file_log_adapter import execute_file_log_query, infer_category

WL = os.path.join(ROOT, "data", "agentrt_fileqa_n100_s20260519.json")

def user_text(it):
    for m in it.get("messages", []):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""

class TestCategoryInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wl = json.load(open(WL))

    def test_inference_matches_the_label_on_every_request(self):
        wrong = [(it.get("category"), infer_category(user_text(it)))
                 for it in self.wl if infer_category(user_text(it)) != it.get("category")]
        self.assertEqual(wrong, [], f"{len(wrong)} mismatches, e.g. {wrong[:3]}")

    def test_execution_is_identical_without_the_label(self):
        """Passing a wrong label must not change the result: the text decides."""
        for it in self.wl[:25]:
            t = user_text(it)
            with_label = execute_file_log_query(it.get("category") or "", t)
            no_label = execute_file_log_query("", t)
            bogus = execute_file_log_query("config_lookup" if it.get("category") != "config_lookup"
                                           else "code_output", t)
            self.assertEqual(with_label.stdout, no_label.stdout)
            self.assertEqual(with_label.stdout, bogus.stdout,
                             "a wrong label still changed the answer; the label is load-bearing")

    def test_unrecognised_text_fails_closed(self):
        r = execute_file_log_query("", "What is the capital of France?")
        self.assertFalse(r.ok)

if __name__ == "__main__":
    unittest.main()
