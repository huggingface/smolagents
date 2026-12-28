from unittest.mock import MagicMock, patch

import pytest

from smolagents.default_tools import WebSearchTool


def test_web_search_raises_on_duckduckgo_bot_challenge():
    tool = WebSearchTool(engine="duckduckgo")
    fake_resp = MagicMock()
    fake_resp.status_code = 202
    fake_resp.text = '<form id="challenge-form" action="//duckduckgo.com/anomaly.js?x=1"></form>'
    fake_resp.raise_for_status.return_value = None

    with patch("requests.get", return_value=fake_resp):
        with pytest.raises(RuntimeError, match="bot challenge"):
            tool.forward("python")


def test_web_search_empty_results_page_still_raises_no_results():
    tool = WebSearchTool(engine="duckduckgo")
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.text = "<html><body><table></table></body></html>"
    fake_resp.raise_for_status.return_value = None

    with patch("requests.get", return_value=fake_resp):
        with pytest.raises(Exception, match="No results found"):
            tool.forward("nonexistent-query")
