from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.search.frontiers import MapGrid
from arena_hearing.team_belief.belief import TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import DoorwayGraph
from arena_hearing.team_belief.hearing import HearingModel
from arena_hearing.team_belief.log import BearingLog, Caller, HeardBearing, Listen
from arena_hearing.team_belief.replay import CallScore, replay, share

type Graph = Callable[[MapGrid], DoorwayGraph]
type Doors = dict[str, tuple[float, float]]

L1 = (5.0, 1.0)
L2 = (9.0, 7.0)
CALLER_B = (1.5, 5.0)
CALLS = 10


def _toward(src: tuple[float, float], dst: tuple[float, float]) -> float:
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def _log(grid: MapGrid, doors: Doors, *, l2_hears: bool = True) -> BearingLog:
    bearings: list[HeardBearing] = []
    for call in range(CALLS):
        t = 10.0 * call + 2.0
        bearings.append(HeardBearing(listener="l1", call=call, caller="b", t_s=t, bearing_rad=_toward(L1, doors["b"])))
        if l2_hears:
            bearings.append(HeardBearing(listener="l2", call=call, caller="b", t_s=t + 0.01, bearing_rad=_toward(L2, doors["bc"])))
    listens = (Listen(listener="l1", start_s=0.0, end_s=10.0 * CALLS, x=L1[0], y=L1[1]), Listen(listener="l2", start_s=0.0, end_s=10.0 * CALLS, x=L2[0], y=L2[1]))
    return BearingLog(grid=grid, listens=listens, bearings=tuple(bearings), callers=(Caller(caller="b", x=CALLER_B[0], y=CALLER_B[1]),))


def _replay(log: BearingLog, graph: DoorwayGraph) -> tuple[CallScore, ...]:
    return replay(log, graph, contestants(graph, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup)))


def test_a_replayed_log_scores_every_call_once(tmp_path: Path, building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    _log(building(), doors).write(tmp_path)
    log = BearingLog.read(tmp_path)
    scores = _replay(log, doorway_graph(log.grid))
    assert [s.call for s in scores] == list(range(CALLS))
    assert all(s.listeners == 2 for s in scores)


def test_the_doorway_graph_finds_the_room_after_every_call_heard_at_two_openings(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    scores = _replay(log, doorway_graph(log.grid))
    assert share(scores, "doorway_graph") == 1.0


def test_a_replay_is_deterministic(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors)
    graph = doorway_graph(log.grid)
    assert _replay(log, graph) == _replay(log, graph)


def test_calls_heard_at_one_opening_do_not_count(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    log = _log(building(), doors, l2_hears=False)
    scores = _replay(log, doorway_graph(log.grid))
    assert math.isnan(share(scores, "doorway_graph"))
    assert share(scores, "doorway_graph", min_listeners=1) >= 0.0


def test_a_log_without_callers_scores_no_hits(building: Callable[[], MapGrid], doorway_graph: Graph, doors: Doors) -> None:
    full = _log(building(), doors)
    log = BearingLog(grid=full.grid, listens=full.listens, bearings=full.bearings, callers=())
    scores = _replay(log, doorway_graph(log.grid))
    assert all(not s.hits for s in scores)
    assert math.isnan(share(scores, "doorway_graph"))
