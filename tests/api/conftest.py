"""Test fixtures for API tests."""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="session")
def client():
    return TestClient(app, raise_server_exceptions=False)


# Header helpers below are retained as no-ops so existing call-sites
# (headers=basic_headers() etc.) continue to work after the tier system
# was removed in the OSS migration. The server ignores these headers.
def free_headers():
    return {}


def basic_headers():
    return {}


def pro_headers():
    return {}


def ultra_headers():
    return {}


ATM_BS_CALL = {"model": "bs", "S": 100, "K": 100, "T": 1.0,
               "r": 0.05, "sigma": 0.20, "q": 0.0, "option_type": "call"}
ATM_BS_PUT = {**ATM_BS_CALL, "option_type": "put"}
ATM_B76 = {"model": "black76", "S": 100, "K": 100, "T": 1.0,
           "r": 0.05, "sigma": 0.20, "option_type": "call"}
ATM_CRR = {"model": "crr", "S": 100, "K": 100, "T": 1.0,
           "r": 0.05, "sigma": 0.20, "q": 0.02, "option_type": "put"}
