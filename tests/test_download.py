"""Тестовое видео: выбор ролика и адреса, без сети."""

import pytest

from flow.analyze import minutes
from flow.download import clip_name, clip_url


def test_clip_by_minutes():
    assert clip_name(20) == "kabukicho_20min.mp4"
    assert clip_url(5).endswith("/releases/download/test-video/kabukicho_5min.mp4")
    with pytest.raises(SystemExit):
        clip_name(7)


def test_minutes_text():
    assert minutes(42) == "42 с"
    assert minutes(1325) == "22 мин 05 с"
