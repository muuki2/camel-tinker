"""Shared pytest configuration.

Live tests call the real Tinker API and cost money. They run only when both
``--run-live`` is passed and ``TINKER_API_KEY`` is set.
"""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest

HIDDEN_KEY = "<TINKER_API_KEY>"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Remove the API key from the report of a test.

    For a failed test, pytest prints the arguments of the function that raised.
    In the Tinker SDK, one of these arguments is the API key.
    """
    report = yield
    key = os.environ.get("TINKER_API_KEY", "")
    if len(key) >= 8:
        if report.longrepr is not None and key in str(report.longrepr):
            report.longrepr = str(report.longrepr).replace(key, HIDDEN_KEY)
        report.sections = [
            (name, content.replace(key, HIDDEN_KEY)) for name, content in report.sections
        ]
    return report


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests marked 'live' (calls the Tinker API; costs money)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_live = config.getoption("--run-live")
    has_key = bool(os.environ.get("TINKER_API_KEY"))
    if run_live and has_key:
        return
    reason = (
        "live test: pass --run-live to enable"
        if not run_live
        else "live test: TINKER_API_KEY is not set"
    )
    skip_live = pytest.mark.skip(reason=reason)
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
