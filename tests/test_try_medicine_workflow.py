import socket

import pytest

from scripts.try_medicine_workflow import _validate_public_image_url


def test_image_url_validation_rejects_non_http_schemes() -> None:
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        _validate_public_image_url("file:///C:/Windows/win.ini")


def test_image_url_validation_rejects_private_addresses(monkeypatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))
        ],
    )

    with pytest.raises(ValueError, match="public IP"):
        _validate_public_image_url("http://example.test/image.jpg")


def test_image_url_validation_accepts_public_addresses(monkeypatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))
        ],
    )

    _validate_public_image_url("https://example.test/image.jpg")


def test_image_url_validation_rejects_nonstandard_ports() -> None:
    with pytest.raises(ValueError, match="standard HTTP/HTTPS ports"):
        _validate_public_image_url("https://example.test:8443/image.jpg")
