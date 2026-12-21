"""The shared pytest configuration must keep the API key out of test reports."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).with_name("conftest.py")
MADE_UP_KEY = "MADEUPKEY" + "q7" * 30
FAILING_TEST = """
import os


def connect(api_key):
    raise RuntimeError("refused " + api_key)


def test_it():
    print("printed", os.environ["TINKER_API_KEY"])
    connect(os.environ["TINKER_API_KEY"])
"""


def test_a_failed_test_does_not_print_the_api_key(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", MADE_UP_KEY)
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(FAILING_TEST)

    # The key is an argument, a local variable, a part of the error and printed text.
    result = pytester.runpytest("--tb=long", "--showlocals")

    result.assert_outcomes(failed=1)
    output = result.stdout.str() + result.stderr.str()
    assert MADE_UP_KEY not in output
    assert "api_key = '<TINKER_API_KEY>'" in output
    assert "printed <TINKER_API_KEY>" in output


def test_a_report_without_the_key_is_not_changed(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", MADE_UP_KEY)
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile("def test_it():\n    assert 1 + 1 == 3\n")

    result = pytester.runpytest()

    result.assert_outcomes(failed=1)
    # The report keeps the form that pytest gave it: the summary line has the cause.
    result.stdout.fnmatch_lines(["*assert (1 + 1) == 3*", "FAILED *test_it - assert*"])
