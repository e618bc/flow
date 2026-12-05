"""Фильтр второго этапа: объект засчитывается, только если стоит у ног человека в центре вырезки."""

from flow.classify import score_boxes


def test_object_at_feet_counts():
    assert score_boxes([["stroller", 0.8, 0.45, 0.5, 0.75, 0.85]]) == {"stroller": 0.8}


def test_object_high_or_aside_is_ignored():
    assert score_boxes([["kick scooter", 0.5, 0.0, 0.5, 0.25, 0.9]]) == {}  # сбоку, у соседа или у столба
    assert score_boxes([["wheelchair", 0.5, 0.4, 0.1, 0.6, 0.45]]) == {}  # в воздухе: не на земле


def test_distractors_not_counted():
    assert score_boxes([["bicycle", 0.9, 0.3, 0.4, 0.7, 0.9], ["motorcycle", 0.7, 0.3, 0.4, 0.7, 0.9]]) == {}
