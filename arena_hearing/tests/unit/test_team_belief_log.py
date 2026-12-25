from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from arena_hearing.search.frontiers import FREE, OCCUPIED, MapGrid
from arena_hearing.team_belief.log import BearingLog, Caller, HeardBearing, Listen


def _log() -> BearingLog:
    data = np.full((20, 30), FREE, dtype=np.int16)
    data[:, 15] = OCCUPIED
    return BearingLog(
        grid=MapGrid(data=data, origin=(-1.0, 2.0), resolution=0.1, occupied_threshold=50),
        listens=(Listen(listener="l1", start_s=0.0, end_s=10.0, x=0.5, y=2.5), Listen(listener="l2", start_s=2.0, end_s=12.0, x=1.5, y=3.0)),
        bearings=(HeardBearing(listener="l1", call=0, caller="c1", t_s=1.0, bearing_rad=0.5), HeardBearing(listener="l2", call=0, caller="c1", t_s=3.0, bearing_rad=-math.pi / 2)),
        callers=(Caller(caller="c1", x=0.2, y=3.1),),
    )


def test_a_written_log_reads_back_equal(tmp_path: Path) -> None:
    log = _log()
    log.write(tmp_path)
    back = BearingLog.read(tmp_path)
    assert back.listens == log.listens
    assert back.bearings == log.bearings
    assert back.callers == log.callers
    assert back.grid.origin == log.grid.origin
    assert back.grid.resolution == log.grid.resolution
    np.testing.assert_array_equal(back.grid.data, log.grid.data)


def test_a_log_without_callers_reads_back_without_truth(tmp_path: Path) -> None:
    log = BearingLog(grid=_log().grid, listens=_log().listens, bearings=_log().bearings, callers=())
    log.write(tmp_path)
    assert BearingLog.read(tmp_path).callers == ()


def test_a_bearing_outside_every_listen_of_its_listener_is_refused() -> None:
    log = _log()
    with pytest.raises(ValueError, match="outside"):
        BearingLog(grid=log.grid, listens=log.listens, bearings=(HeardBearing(listener="l1", call=1, caller="c1", t_s=11.0, bearing_rad=0.0),), callers=log.callers)


def test_a_missing_bearing_table_names_the_file(tmp_path: Path) -> None:
    _log().write(tmp_path)
    (tmp_path / "bearings.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="bearings.parquet"):
        BearingLog.read(tmp_path)


def test_calls_group_the_bearings_of_one_call_in_time_order() -> None:
    calls = _log().calls()
    assert [call for call, _ in calls] == [0]
    assert [b.listener for b in calls[0][1]] == ["l1", "l2"]
