from unittest.mock import patch

import pytest

from tools.think_proxy import check


@pytest.mark.parametrize("address, hint", [
    ("http://1.2.3.4:8000:8000", "端口写了两遍"),
    ("http://[::1]:8000:8000", "端口写了两遍"),
    ("http://model:8000/edge/v1", "不要带路径"),
    ("http://model:bad", "端口格式不对"),
])
def test_bad_address_stops_before_connecting(address, hint):
    with patch("socket.create_connection") as connect, pytest.raises(SystemExit, match=hint):
        check(address)
    connect.assert_not_called()


def test_ipv6_with_port():
    with patch("socket.create_connection") as connect:
        check("https://[::1]:8000/")
    connect.assert_called_once_with(("::1", 8000), timeout=5)
