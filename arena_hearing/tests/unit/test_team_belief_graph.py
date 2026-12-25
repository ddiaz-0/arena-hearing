from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from arena_hearing.search.frontiers import MapGrid
from arena_hearing.team_belief.graph import DoorwayGraph, free_space_routes

type Building = Callable[..., MapGrid]
type Graph = Callable[[MapGrid], DoorwayGraph]

CORRIDOR = (5.0, 1.0)
ROOM_B = (2.0, 6.0)
ROOM_C = (9.0, 6.0)


def _cell(grid: MapGrid, xy: tuple[float, float]) -> tuple[int, int]:
    return int((xy[1] - grid.origin[1]) / grid.resolution), int((xy[0] - grid.origin[0]) / grid.resolution)


def test_doors_split_the_map_into_rooms(building: Building, doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    assert len({graph.room_at(CORRIDOR), graph.room_at(ROOM_B), graph.room_at(ROOM_C)}) == 3
    assert len(graph.doorways) == 3
    assert not any(d.frontier for d in graph.doorways)


def test_a_wall_cell_belongs_to_no_room(building: Building, doorway_graph: Graph) -> None:
    graph = doorway_graph(building())
    assert graph.room_at((6.05, 6.0)) == -1


def test_a_cell_in_the_listeners_room_points_at_itself(building: Building, doorway_graph: Graph) -> None:
    grid = building()
    routes = doorway_graph(grid).routes((1.0, 1.0))
    r, c = _cell(grid, (8.0, 1.0))
    assert routes.openings[r, c] == 0
    assert routes.target_x[r, c] == pytest.approx(8.05)
    assert routes.distance[r, c] == pytest.approx(math.hypot(7.05, 0.05), abs=0.01)


def test_a_cell_behind_one_door_points_at_that_door(building: Building, doorway_graph: Graph, doors: dict[str, tuple[float, float]]) -> None:
    grid = building()
    routes = doorway_graph(grid).routes((1.0, 1.0))
    r, c = _cell(grid, ROOM_B)
    assert routes.openings[r, c] == 1
    assert (routes.target_x[r, c], routes.target_y[r, c]) == pytest.approx(doors["b"], abs=0.06)


def test_a_cell_behind_two_doors_points_at_the_first_door_from_the_listener(building: Building, doorway_graph: Graph, doors: dict[str, tuple[float, float]]) -> None:
    grid = building()
    listener = (11.0, 1.0)
    routes = doorway_graph(grid).routes(listener)
    target = (1.0, 7.0)
    r, c = _cell(grid, target)
    assert routes.openings[r, c] == 2
    assert (routes.target_x[r, c], routes.target_y[r, c]) == pytest.approx(doors["c"], abs=0.06)
    via = math.dist(listener, doors["c"]) + math.dist(doors["c"], doors["bc"]) + math.dist(doors["bc"], (1.05, 7.05))
    assert routes.distance[r, c] == pytest.approx(via, abs=0.15)


def test_a_listener_in_a_doorway_hears_both_rooms_directly(building: Building, doorway_graph: Graph, doors: dict[str, tuple[float, float]]) -> None:
    grid = building()
    routes = doorway_graph(grid).routes(doors["b"])
    for xy in (ROOM_B, CORRIDOR):
        r, c = _cell(grid, xy)
        assert routes.openings[r, c] == 0


def test_a_frontier_is_the_doorway_into_unknown_space(building: Building, doorway_graph: Graph) -> None:
    grid = building(unknown_from_col=105)
    graph = doorway_graph(grid)
    assert sum(d.frontier for d in graph.doorways) == 1
    routes = graph.routes((8.0, 5.0))
    r, c = _cell(grid, (11.5, 5.0))
    assert graph.room_at((11.5, 5.0)) == graph.unknown_room
    assert routes.openings[r, c] == 1
    assert routes.target_x[r, c] == pytest.approx(10.45, abs=0.06)


def test_free_space_routes_point_every_cell_at_itself(building: Building, doorway_graph: Graph) -> None:
    grid = building()
    routes = free_space_routes(doorway_graph(grid), (1.0, 1.0))
    r, c = _cell(grid, ROOM_B)
    assert routes.openings[r, c] == 0
    assert (routes.target_x[r, c], routes.target_y[r, c]) == pytest.approx((2.05, 6.05))
    assert routes.distance[r, c] == pytest.approx(math.hypot(1.05, 5.05))


def test_a_listener_outside_the_map_is_refused(building: Building, doorway_graph: Graph) -> None:
    with pytest.raises(ValueError, match="outside"):
        doorway_graph(building()).routes((-3.0, 1.0))
