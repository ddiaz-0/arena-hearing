from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from arena_rclpy_mixins.params import configure

from arena_hearing.params import HearingModelGroup, TeamBeliefGroup
from arena_hearing.team_belief.belief import TeamBeliefConfig, contestants
from arena_hearing.team_belief.graph import default_graph
from arena_hearing.team_belief.hearing import HearingModel
from arena_hearing.team_belief.log import BearingLog
from arena_hearing.team_belief.pilot import read_pilot_log
from arena_hearing.team_belief.replay import CallScore, replay, share

METHOD_FIGURE = Path(__file__).parents[1] / "data" / "method_figure" / "method-figure-log.csv"


@pytest.fixture(scope="module")
def method_figure() -> BearingLog:
    return read_pilot_log(METHOD_FIGURE)


def _replay(log: BearingLog) -> tuple[CallScore, ...]:
    graph = default_graph(log.grid)
    return replay(log, graph, contestants(graph, configure(HearingModel, HearingModelGroup), configure(TeamBeliefConfig, TeamBeliefGroup)))


def _edited(tmp_path: Path, column: str, value: str) -> Path:
    """The method figure log with one column of its last row changed."""
    (tmp_path / "world.yaml").write_bytes(METHOD_FIGURE.with_name("world.yaml").read_bytes())
    with METHOD_FIGURE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[-1][column] = value
    path = tmp_path / "log.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_the_method_figure_log_holds_twenty_calls_of_one_caller_at_three_listeners(method_figure: BearingLog) -> None:
    assert len(method_figure.callers) == 1
    assert len(method_figure.listens) == 3
    assert [len(bearings) for _, bearings in method_figure.calls()] == [3] * 20


def test_the_graph_agrees_with_the_routes_the_simulator_logged(method_figure: BearingLog) -> None:
    graph = default_graph(method_figure.grid)
    with METHOD_FIGURE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))[:3]
    assert len({row["listener"] for row in rows}) == 3
    for row in rows:
        routes = graph.routes((float(row["lx"]), float(row["ly"])))
        cell = graph.cell_of((float(row["caller_x"]), float(row["caller_y"])))
        assert routes.openings[cell] == int(row["l_doors"])
        assert routes.distance[cell] == pytest.approx(float(row["l_route_m"]), abs=0.1)
        if row["door_x"]:
            assert (routes.target_x[cell], routes.target_y[cell]) == pytest.approx((float(row["door_x"]), float(row["door_y"])), abs=0.1)


@pytest.mark.parametrize("belief", ["doorway_graph", "free_space", "per_robot"])
def test_every_belief_replays_the_method_figure_log_into_the_callers_room(method_figure: BearingLog, belief: str) -> None:
    scores = _replay(method_figure)
    assert len(scores) == 20
    assert share(scores, belief) == 1.0


def test_the_method_figure_replay_is_deterministic(method_figure: BearingLog) -> None:
    assert _replay(method_figure) == _replay(method_figure)


def test_a_call_a_listener_missed_gives_no_bearing(tmp_path: Path) -> None:
    log = read_pilot_log(_edited(tmp_path, "detected", "0"))
    assert [len(bearings) for _, bearings in log.calls()] == [3] * 19 + [2]


def test_a_pilot_log_of_two_scenes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pos"):
        read_pilot_log(_edited(tmp_path, "pos", "6"))


def test_calls_are_spaced_by_the_call_period() -> None:
    log = read_pilot_log(METHOD_FIGURE, call_period_s=4.0)
    first, second = (bearings[0].t_s for _, bearings in log.calls()[:2])
    assert second - first == pytest.approx(4.0, abs=0.1)
    assert all(math.isclose(listen.end_s, 80.0) for listen in log.listens)
