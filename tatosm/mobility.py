"""Mobility providers.

Every provider exposes the same interface:

    prov.n_vehicles          -> int, size of the fixed vehicle-ID space
    prov.n_slots             -> int
    prov.state(t)            -> (pos [N,2] m, vel [N,2] m/s, present [N] bool)
    prov.rsu_positions()     -> [R,2] m

Three providers are implemented:
  * SyntheticHighway : multi-lane highway, Gaussian speeds, wrap-around.
  * FCDTrace         : SUMO floating-car-data (``--fcd-output``) XML file.
  * CSVTrace         : any real trajectory file with columns
                       (vehicle_id, time_s, x_m, y_m[, speed]) e.g. NGSIM.
Traces are resampled to the simulator slot, re-indexed, and RSUs are placed
along the principal axis of the trace with the configured spacing.
"""
from __future__ import annotations
import gzip
import numpy as np


class SyntheticHighway:
    def __init__(self, cfg, rng, n_vehicles):
        self.cfg = cfg
        self.n_vehicles = n_vehicles
        self.n_slots = cfg.n_slots
        L = cfg.road_length
        lane = rng.integers(0, cfg.n_lanes, n_vehicles)
        direction = np.where(lane < cfg.n_lanes // 2, 1.0, -1.0)
        speed = np.clip(rng.normal(cfg.speed_mean, cfg.speed_std, n_vehicles), 8.0, 40.0)
        self.x0 = rng.uniform(0, L, n_vehicles)
        self.y = (lane + 0.5) * cfg.lane_width
        self.vx = direction * speed
        # small speed fluctuation per slot (random walk on speed, bounded)
        self.dv = rng.normal(0, 0.5, (cfg.n_slots, n_vehicles))
        vx = np.empty((cfg.n_slots, n_vehicles))
        cur = self.vx.copy()
        for t in range(cfg.n_slots):
            cur = cur + self.dv[t] * np.sign(cur)
            cur = np.sign(cur) * np.clip(np.abs(cur), 8.0, 40.0)
            vx[t] = cur
        self._vx = vx
        self._x = np.mod(self.x0 + np.cumsum(vx, axis=0) * cfg.slot, L)

    def state(self, t):
        pos = np.stack([self._x[t], self.y], axis=1)
        vel = np.stack([self._vx[t], np.zeros(self.n_vehicles)], axis=1)
        return pos, vel, np.ones(self.n_vehicles, bool)

    def rsu_positions(self):
        c = self.cfg
        xs = (np.arange(c.n_rsu) + 0.5) * c.road_length / c.n_rsu
        return np.stack([xs, np.full(c.n_rsu, c.n_lanes * c.lane_width / 2)], 1)


class _TraceBase:
    """Common code: dense arrays built from (id, t, x, y) records."""

    def _build(self, ids, ts, xs, ys, cfg, t_start=None, max_vehicles=None, rng=None):
        ts = np.asarray(ts, float)
        t0 = ts.min() if t_start is None else t_start
        slot_idx = np.floor((ts - t0) / cfg.slot).astype(int)
        keep = (slot_idx >= 0) & (slot_idx < cfg.n_slots)
        ids, slot_idx = np.asarray(ids)[keep], slot_idx[keep]
        xs, ys = np.asarray(xs, float)[keep], np.asarray(ys, float)[keep]
        uniq, inv = np.unique(ids, return_inverse=True)
        if max_vehicles is not None and len(uniq) > max_vehicles:
            # keep the vehicles present for the longest time
            dwell = np.bincount(inv)
            chosen = np.argsort(-dwell, kind="stable")[:max_vehicles]
            remap = -np.ones(len(uniq), int)
            remap[chosen] = np.arange(len(chosen))
            inv = remap[inv]
            m = inv >= 0
            inv, slot_idx, xs, ys = inv[m], slot_idx[m], xs[m], ys[m]
            n = len(chosen)
        else:
            n = len(uniq)
        T = cfg.n_slots
        X = np.full((T, n), np.nan)
        Y = np.full((T, n), np.nan)
        X[slot_idx, inv] = xs
        Y[slot_idx, inv] = ys
        # rotate so that the principal axis is x (RSUs are placed along it)
        P = np.stack([X[~np.isnan(X)], Y[~np.isnan(Y)]], 1)
        mu = P.mean(0)
        _, _, vt = np.linalg.svd(P - mu, full_matrices=False)
        R = vt  # rows = principal directions
        Xc, Yc = X - mu[0], Y - mu[1]
        self._x = R[0, 0] * Xc + R[0, 1] * Yc
        self._y = R[1, 0] * Xc + R[1, 1] * Yc
        self._x -= np.nanmin(self._x)
        self.present_mask = ~np.isnan(self._x)
        vx = np.zeros_like(self._x)
        vy = np.zeros_like(self._y)
        vx[1:] = (self._x[1:] - self._x[:-1]) / cfg.slot
        vy[1:] = (self._y[1:] - self._y[:-1]) / cfg.slot
        vx[0], vy[0] = vx[1], vy[1]
        self._vx, self._vy = np.nan_to_num(vx), np.nan_to_num(vy)
        self.n_vehicles, self.n_slots, self.cfg = n, T, cfg
        self.extent = float(np.nanmax(self._x))

    def state(self, t):
        pres = self.present_mask[t]
        x = np.where(pres, self._x[t], 1e9)  # absent vehicles placed far away
        y = np.where(pres, self._y[t], 1e9)
        return (np.stack([x, y], 1), np.stack([self._vx[t], self._vy[t]], 1), pres)

    def rsu_positions(self):
        c = self.cfg
        n = max(1, int(round(self.extent / (2 * c.rsu_range))))
        xs = (np.arange(n) + 0.5) * self.extent / n
        ymid = float(np.nanmedian(self._y))
        return np.stack([xs, np.full(n, ymid)], 1)


class FCDTrace(_TraceBase):
    """SUMO FCD output (xml or xml.gz), produced with
    ``sumo -c x.sumocfg --fcd-output fcd.xml --device.fcd.period 1``."""

    def __init__(self, path, cfg, t_start=None, max_vehicles=None):
        import xml.etree.ElementTree as ET
        opener = gzip.open if str(path).endswith(".gz") else open
        ids, ts, xs, ys = [], [], [], []
        t = None
        with opener(path, "rb") as fh:
            for ev, el in ET.iterparse(fh, events=("start", "end")):
                if ev == "start" and el.tag == "timestep":
                    t = float(el.get("time"))
                elif ev == "end" and el.tag == "vehicle":
                    ids.append(el.get("id")); ts.append(t)
                    xs.append(float(el.get("x"))); ys.append(float(el.get("y")))
                    el.clear()
                elif ev == "end" and el.tag == "timestep":
                    el.clear()
        self._build(ids, ts, xs, ys, cfg, t_start, max_vehicles)


class CSVTrace(_TraceBase):
    """Real trajectories (e.g. NGSIM, converted to metres).

    ``columns`` maps the canonical names id,t,x,y to the file's columns;
    ``scale`` converts coordinates to metres (NGSIM is in feet: 0.3048) and
    ``tscale`` converts time to seconds (NGSIM Global_Time is in ms: 1e-3).
    """

    def __init__(self, path, cfg, columns=None, scale=1.0, tscale=1.0,
                 t_start=None, max_vehicles=None, filter_query=None):
        import pandas as pd
        columns = columns or {"id": "id", "t": "t", "x": "x", "y": "y"}
        df = pd.read_csv(path, usecols=list(set(columns.values())))
        if filter_query:
            df = df.query(filter_query)
        t = df[columns["t"]].to_numpy(float) * tscale
        self._build(df[columns["id"]].to_numpy(), t,
                    df[columns["x"]].to_numpy(float) * scale,
                    df[columns["y"]].to_numpy(float) * scale,
                    cfg, t_start, max_vehicles)
