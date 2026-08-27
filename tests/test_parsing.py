"""Tests for the pure parsing/voting functions in scripts/ai_review.py.

These functions decide what gets published to a PR. They had no test coverage,
and two of them fail open — a malformed model response silently becomes an
accepted finding. The cases below are derived from real production behaviour
(see the corpus of 42 workflow runs referenced in the PR description).

Run: python3 -m unittest discover -s tests
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import ai_review as ar


def parse_verdict(v_text: str) -> bool:
    """Mirror of the verdict extraction in run_validation().

    Kept in sync with ai_review.run_validation; if that logic moves into a
    named function, import it here instead.
    """
    m = re.search(r"verdict\s*::\s*(KEEP|DISMISS)", v_text, re.IGNORECASE)
    return m.group(1).upper() == "DISMISS" if m else False


class ValidatorVerdictParsing(unittest.TestCase):
    """The validator is the only stage that filters findings. It must never
    turn an unreadable response into an accept."""

    def test_exact_format_is_honoured(self):
        self.assertTrue(parse_verdict("verdict:: DISMISS\nreason:: not reachable"))
        self.assertFalse(parse_verdict("verdict:: KEEP\nreason:: real bug"))

    def test_case_and_markdown_variants_still_parse(self):
        for text in (
            "Verdict:: Dismiss\nReason:: no",
            "**verdict:: DISMISS**\nreason:: no",
            "  verdict::DISMISS",
        ):
            with self.subTest(text=text):
                self.assertTrue(parse_verdict(text))

    def test_single_colon_is_read_as_accept(self):
        """Regression guard: the model dismissed it, the code publishes it."""
        self.assertFalse(parse_verdict("verdict: DISMISS\nreason: impossible trace"))

    def test_json_response_is_read_as_accept(self):
        self.assertFalse(parse_verdict('{"verdict": "DISMISS", "reason": "impossible"}'))

    def test_fenced_json_is_read_as_accept(self):
        self.assertFalse(
            parse_verdict('```json\n{"verdict": "DISMISS"}\n```')
        )

    def test_truncated_reasoning_is_read_as_accept(self):
        """run_validation caps the response at max_tokens=200. A model that
        reasons before answering never reaches the verdict line."""
        truncated = (
            "Let me analyze this finding. The claim is that normalizeRUC "
            "preserves letters. Looking at line 183, the function filters on "
            "alphanumerics. To decide whether this is real I need to consider "
            "what a stray character does to the length comparison, because if "
            "we strip to digits only the result would be 10 characters rather "
            "than 11, which means the comparison could never"
        )
        self.assertFalse(parse_verdict(truncated))

    def test_empty_response_is_read_as_accept(self):
        self.assertFalse(parse_verdict(""))

    def test_dismiss_in_reasoning_with_keep_verdict(self):
        """Adversarial: the word DISMISS appears before the real verdict.
        First match wins, so this is read as a dismissal despite the KEEP."""
        text = "I considered whether to verdict:: DISMISS but decided verdict:: KEEP"
        self.assertTrue(parse_verdict(text))

    def test_two_conflicting_verdicts_resolve_to_the_first(self):
        self.assertFalse(parse_verdict("verdict:: KEEP\n...\nverdict:: DISMISS"))


class FindingIdentity(unittest.TestCase):
    """Finding.key is the majority-vote grouping key. It hashes the title
    text, so two models describing the same defect never agree."""

    @staticmethod
    def f(title, line=42, path="src/queue.py"):
        return ar.Finding("High", title, path, line, "r", "f", "t")

    def test_same_defect_different_wording_does_not_group(self):
        a = self.f("Race condition when two workers claim the same job")
        b = self.f("Concurrent job claim can lose the state update")
        self.assertNotEqual(a.key, b.key)

    def test_same_defect_one_line_apart_does_not_group(self):
        self.assertNotEqual(self.f("Race in job claim").key,
                            self.f("Race in job claim", line=43).key)

    def test_identical_finding_groups(self):
        self.assertEqual(self.f("Race in job claim").key,
                         self.f("Race in job claim").key)

    def test_path_prefixes_are_normalised(self):
        self.assertEqual(self.f("X", path="a/src/queue.py").key,
                         self.f("X", path="src/queue.py").key)


class VoteThreshold(unittest.TestCase):
    """The adaptive threshold is bimodal: with heterogeneous models it either
    suppresses everything (all passes healthy) or filters nothing (any pass
    failed). Encoded here so a future clusterer must change these numbers."""

    @staticmethod
    def effective_min_votes(min_votes, n_models, successful):
        if successful >= n_models:
            return min(min_votes, successful)
        return max(1, min_votes - (n_models - successful))

    def test_all_passes_healthy_requires_consensus(self):
        self.assertEqual(self.effective_min_votes(2, 3, 3), 2)

    def test_one_failed_pass_disables_the_filter(self):
        self.assertEqual(self.effective_min_votes(2, 3, 2), 1)

    def test_two_failed_passes_disable_the_filter(self):
        self.assertEqual(self.effective_min_votes(2, 3, 1), 1)


class FindingBlockParsing(unittest.TestCase):
    def test_parses_a_well_formed_block(self):
        block = (
            "===FINDING===\n"
            "severity:: High\n"
            "title:: Something breaks\n"
            "file:: src/x.py\n"
            "line:: 10\n"
            "reasoning:: because\n"
            "fix:: do this\n"
            "trace:: N/A\n"
            "===END_FINDING==="
        )
        found = ar.parse_findings(block)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].file, "src/x.py")
        self.assertEqual(found[0].line, 10)

    def test_single_colon_format_yields_nothing(self):
        """The multireview skill emits `severity:` (one colon). Its output
        cannot be fed to this parser."""
        block = (
            "===FINDING===\n"
            "severity: High\n"
            "title: Something breaks\n"
            "file: src/x.py\n"
            "line: 10\n"
            "===END_FINDING==="
        )
        self.assertEqual(ar.parse_findings(block), [])

    def test_line_ranges_take_the_first_number(self):
        block = ("===FINDING===\nseverity:: Low\ntitle:: t\nfile:: a.py\n"
                 "line:: 42-45\nreasoning:: r\nfix:: f\ntrace:: N/A\n===END_FINDING===")
        self.assertEqual(ar.parse_findings(block)[0].line, 42)

    def test_block_without_file_is_dropped(self):
        block = ("===FINDING===\nseverity:: Low\ntitle:: t\n"
                 "line:: 1\nreasoning:: r\nfix:: f\ntrace:: N/A\n===END_FINDING===")
        self.assertEqual(ar.parse_findings(block), [])


if __name__ == "__main__":
    unittest.main()
