"""Приложение: вход по паролю для доступа из локальной сети."""

import base64

from flow.app import password_ok


def basic(user: str, pw: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


def test_password_required_only_when_set():
    assert password_ok(None, None)
    assert not password_ok(None, "secret")
    assert not password_ok(basic("any", "wrong"), "secret")
    assert password_ok(basic("any", "secret"), "secret")
    assert password_ok(basic("", "пароль:с:двоеточием"), "пароль:с:двоеточием")
    assert not password_ok("Basic !!!", "secret")
