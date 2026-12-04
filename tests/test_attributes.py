"""Привязка объектов к людям по геометрии рамок."""

from collections import Counter

import numpy as np

from flow.attributes import associate, summarize
from flow.detection import Detections
from flow.tracking import TrackPoint


def person(x, y, h=100.0):
    return TrackPoint(0.0, x - 0.2 * h, y - h, x + 0.2 * h, y, 0.9)


def dets(*items):
    boxes = [b for _, b in items]
    return Detections(np.array(boxes, np.float32), np.full(len(items), 0.8, np.float32),
                      np.array([c for c, _ in items], np.int32))


def test_bicycle_under_person_and_dog_at_feet_of_the_other():
    people = {1: person(200, 500), 2: person(600, 500)}
    found = associate(people, dets((1, [170, 440, 240, 505]), (16, [640, 470, 690, 500])))
    assert found == {1: {"bicycle"}, 2: {"dog"}}


def test_umbrella_above_head():
    found = associate({1: person(300, 500)}, dets((25, [260, 380, 340, 420])))
    assert found[1] == {"umbrella"}


def test_far_object_is_not_attached():
    found = associate({1: person(300, 500)}, dets((1, [900, 440, 980, 505])))
    assert found[1] == set()


def test_object_goes_to_nearest_person_only():
    people = {1: person(300, 500), 2: person(340, 500)}
    found = associate(people, dets((1, [305, 440, 375, 505])))
    assert found == {1: set(), 2: {"bicycle"}}


def test_summary_mode_needs_enough_frames():
    assert summarize(Counter({"bicycle": 8}), 10)["mode"] == "bicycle"
    assert summarize(Counter({"bicycle": 1}), 10)["mode"] == "walking"
