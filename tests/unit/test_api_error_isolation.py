"""Unexpected worker errors retain diagnostics internally without leaking to clients."""

import logging

import pytest
from fastapi import HTTPException

import api_server
from isolated_processing import ProcessLimits


def test_unexpected_worker_value_error_is_logged_but_not_returned(monkeypatch, caplog):
    def fail(*_args, **_kwargs):
        raise ValueError("internal dataset value")

    monkeypatch.setattr(api_server, "run_isolated", fail)
    with caplog.at_level(logging.ERROR, logger="api_server"), pytest.raises(HTTPException) as caught:
        api_server.isolated(lambda: None, limits=ProcessLimits())
    assert caught.value.status_code == 422
    assert caught.value.detail == "Traitement impossible pour ces données ou ces options."
    assert "internal dataset value" not in caught.value.detail
    assert any(record.exc_info and record.exc_info[0] is ValueError for record in caplog.records)
