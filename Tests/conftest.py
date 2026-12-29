"""Slow tests (marked with @pytest.mark.slow) run only with:  python3 -m pytest --runslow"""
import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="also run the slow tests")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--runslow"):
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="slow test: use --runslow"))
