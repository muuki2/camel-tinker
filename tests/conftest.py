"""Shared pytest configuration.

Live tests call the real Tinker API and cost money. They run only when both
``--run-live`` is passed and ``TINKER_API_KEY`` is set.
"""

from __future__ import annotations

import os

import pytest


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
