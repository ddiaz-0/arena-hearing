"""Replay of a bearing log through several beliefs, scored after every call as in Hypothesis 1b.

Between heard bearings every belief fades and each listener that was listening adds its silence. After the last
bearing of a call, a belief hits when the rooms of all logged callers are its rooms of largest mass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import attrs

from arena_hearing.team_belief.belief import Belief
from arena_hearing.team_belief.graph import DoorwayGraph
from arena_hearing.team_belief.log import BearingLog, Listen


@attrs.frozen
class CallScore:
    """Per belief, its rooms of largest mass after the call and, with caller truth, whether they hold every caller."""

    call: int
    t_s: float
    listeners: int
    best: dict[str, tuple[int, ...]]
    hits: dict[str, bool]


def _silence(beliefs: Mapping[str, Belief], listens: Sequence[Listen], start_s: float, end_s: float) -> None:
    for belief in beliefs.values():
        belief.fade(end_s - start_s)
        for listen in listens:
            overlap = min(listen.end_s, end_s) - max(listen.start_s, start_s)
            if overlap > 0.0:
                belief.silence(listen.listener, (listen.x, listen.y), overlap)


def replay(log: BearingLog, graph: DoorwayGraph, beliefs: Mapping[str, Belief]) -> tuple[CallScore, ...]:
    """Feeds every belief the same log in time order; the beliefs must be fresh."""
    truth = {graph.room_at((caller.x, caller.y)) for caller in log.callers}
    count = max(len(log.callers), 1)
    calls = log.calls()
    remaining = {call: len(bearings) for call, bearings in calls}
    by_call = dict(calls)
    clock = min((listen.start_s for listen in log.listens), default=0.0)
    scores: list[CallScore] = []
    for bearing in sorted(log.bearings, key=lambda b: b.t_s):
        _silence(beliefs, log.listens, clock, bearing.t_s)
        clock = max(clock, bearing.t_s)
        listen = log.listen_of(bearing)
        for belief in beliefs.values():
            belief.hear(bearing.listener, (listen.x, listen.y), bearing.bearing_rad, bearing.t_s)
        remaining[bearing.call] -= 1
        if remaining[bearing.call]:
            continue
        heard_from = {(heard.x, heard.y) for heard in map(log.listen_of, by_call[bearing.call])}
        best = {name: belief.best_rooms(count) for name, belief in beliefs.items()}
        hits = {name: truth <= set(rooms) for name, rooms in best.items()} if truth else {}
        scores.append(CallScore(call=bearing.call, t_s=bearing.t_s, listeners=len(heard_from), best=best, hits=hits))
    return tuple(scores)


def share(scores: Sequence[CallScore], name: str, *, min_listeners: int = 2) -> float:
    """Share of calls heard at min_listeners or more openings after which the belief named hit, nan without any."""
    counted = [score.hits[name] for score in scores if score.listeners >= min_listeners and name in score.hits]
    return sum(counted) / len(counted) if counted else math.nan
