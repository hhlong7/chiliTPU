"""Slice schedule for the TPU video: part_ctrl's rules (rtl/part_ctrl.sv) on two networks.

A small event model, not the RTL: N tile by N tile, each tenant asks part_ctrl for slices,
keeps them if the best count did not change, else drains, gives them back and asks again.
Pass timing follows sw/py/cyclemodel.py with shadow weights on. Cycle counts are ESTIMATES.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ROWS = 12
SLICE = 3          # columns per slice
SLICES = 4


@dataclass(frozen=True)
class Layer:
    name: str
    M: int
    K: int
    N: int

    @property
    def kt(self) -> int:
        return -(-self.K // ROWS)


LENET = [Layer("conv1", 576, 25, 6), Layer("conv2", 64, 150, 16), Layer("fc1", 1, 256, 120),
         Layer("fc2", 1, 120, 84), Layer("fc3", 1, 84, 10)]
# The layer mix the RTL ran as tenant B next to LeNet-5 (results/m4.md, sw/py/vecgen.py cases
# n_multi_tile, tall_m, fc_like, k_gt_rows_n_gt_cols), with short names for the video.
MIX = [Layer("wide", 3, 12, 37), Layer("tall", 200, 25, 6), Layer("fc", 1, 256, 120), Layer("deep", 5, 100, 25)]


def work_from(layers: list[Layer], i: int) -> int:
    """fw/src/main.c: work left from layer i on = sum of M * kt * ceil(N / 3)."""
    return sum(L.M * L.kt * -(-L.N // SLICE) for L in layers[i:])


@dataclass
class Tenant:
    name: str
    layers: list[Layer]
    li: int = 0                  # current layer
    n0: int = 0                  # next output column of the current layer
    count: int = 0               # slices held
    t: int = 0                   # time this tenant is ready for its next request
    fresh: bool = True           # next tile pays the first weight load
    done: bool = False
    releasing: bool = False      # draining: still holds its slices until t
    finishing: bool = False      # last drain: holds its slices until t, then done
    cap_now: int = 0             # cap and work part_ctrl sees: from this tenant's latest request
    work_now: int = 0
    log: list = field(default_factory=list)   # (t0, t1, count, layer name, kind)

    @property
    def cap(self) -> int:
        left = self.layers[self.li].N - self.n0
        return min(SLICES, -(-left // SLICE))

    @property
    def work(self) -> int:
        return work_from(self.layers, self.li)


def targets(mode: str, a: Tenant, b: Tenant) -> tuple[int, int]:
    act_a, act_b = not (a.done or a.finishing), not (b.done or b.finishing)
    if not (act_a and act_b):
        return (min(SLICES, a.cap_now) if act_a else 0), (min(SLICES, b.cap_now) if act_b else 0)
    if mode == "dynamic" and a.work_now > 2 * b.work_now:
        ba, bb = 3, 1
    elif mode == "dynamic" and b.work_now > 2 * a.work_now:
        ba, bb = 1, 3
    else:
        ba, bb = 2, 2
    ta, tb = min(ba, a.cap_now), min(bb, b.cap_now)
    ta2 = min(a.cap_now, ba + (bb - tb))      # slices one cannot use go to the other
    tb2 = min(b.cap_now, bb + (ba - ta))
    return ta2, tb2


def simulate(mode: str, net_a: list[Layer], net_b: list[Layer]) -> tuple[Tenant, Tenant, int]:
    a, b = Tenant("A", net_a), Tenant("B", net_b)
    ten = [a, b]
    for x in ten:
        x.cap_now, x.work_now = x.cap, x.work
    while not (a.done and b.done):
        me = min((x for x in ten if not x.done), key=lambda x: (x.t, x.name))
        other = b if me is a else a
        if me.releasing or me.finishing:               # the drain is over: slices go back now
            me.count, me.fresh, me.releasing = 0, True, False
            if me.finishing:
                me.done = True
            continue
        me.cap_now, me.work_now = me.cap, me.work      # this request's cap and work
        ta, tb = targets(mode, a, b)
        want = ta if me is a else tb
        if me.count and want != me.count:              # release: drain, give back, ask again
            drain = ROWS + me.count * SLICE - 1
            me.log.append((me.t, me.t + drain, me.count, me.layers[me.li].name, "drain"))
            me.t += drain
            me.releasing = True
            continue
        if not me.count:
            free = SLICES - other.count
            got = min(want, free)
            if got < 1:                                 # wait for the other tenant's next event
                me.t = max(me.t, min(x.t for x in ten if x is not me and not x.done) + 1)
                continue
            me.count = got
        L = me.layers[me.li]
        w = min(me.count * SLICE, L.N - me.n0)
        dur = (ROWS if me.fresh else 0) + L.kt * max(L.M, ROWS)
        me.log.append((me.t, me.t + dur, me.count, L.name, "run"))
        me.t += dur
        me.fresh = False
        me.n0 += w
        if me.n0 >= L.N:
            me.li, me.n0 = me.li + 1, 0
            if me.li == len(me.layers):
                drain = ROWS + w - 1
                me.log.append((me.t, me.t + drain, me.count, L.name, "drain"))
                me.t += drain
                me.finishing = True
    return a, b, max(a.t, b.t)


if __name__ == "__main__":
    for mode in ("equal", "dynamic"):
        a, b, end = simulate(mode, LENET, LENET)
        print(mode, "end", end, "A", a.t, "B", b.t)
        for x in (a, b):
            print(" ", x.name, [(t0, t1, c, n, k) for t0, t1, c, n, k in x.log][:60])
