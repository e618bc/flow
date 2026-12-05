"""Люди в машинах не считаются пешеходами (эксперимент 013)."""

import numpy as np

from flow.detection import Detections, pedestrians, people_in_vehicles


def dets(*rows):
    a = np.array([r[:4] for r in rows], np.float32)
    return Detections(a, np.array([r[5] for r in rows], np.float32), np.array([r[4] for r in rows], np.int32))


CAR = (100, 100, 400, 250, 2, 0.9)


def test_driver_inside_car_is_dropped():
    d = dets(CAR, (150, 130, 200, 190, 0, 0.6))  # голова и плечи в окне, низ рамки выше низа машины
    assert people_in_vehicles(d).tolist() == [False, True]
    assert len(pedestrians(d).cls) == 0


def test_pedestrian_in_front_of_car_is_kept():
    d = dets(CAR, (200, 120, 250, 280, 0, 0.8))  # ступни ниже низа машины — стоит перед ней
    assert people_in_vehicles(d).tolist() == [False, False]


def test_pedestrian_behind_sedan_is_kept():
    d = dets(CAR, (200, 40, 240, 245, 0, 0.8))  # голова над крышей: внутри рамки машины меньше 80% площади
    assert people_in_vehicles(d).tolist() == [False, False]


def test_weak_vehicle_box_is_ignored():
    d = dets((100, 100, 400, 250, 2, 0.1), (150, 130, 200, 190, 0, 0.6))
    assert people_in_vehicles(d).tolist() == [False, False]


def test_standing_pedestrian_behind_big_van_is_kept():
    van = (0, 500, 900, 1080, 2, 0.9)  # фургон на переднем плане: рамка накрывает и улицу за ним
    d = dets(van, (400, 560, 440, 680, 0, 0.8))  # стоит в полный рост: высота втрое больше ширины
    assert people_in_vehicles(d).tolist() == [False, False]


def test_head_above_truck_cab_is_kept():
    truck = (100, 100, 400, 300, 7, 0.9)
    d = dets(truck, (120, 100, 160, 150, 0, 0.6))  # голова и плечи у самого верха рамки грузовика — человек за ним
    assert people_in_vehicles(d).tolist() == [False, False]
