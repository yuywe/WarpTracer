"""Layered tracks from a car's per-layer Cartographer maps, for PPO and the demos.

race_stack's warptracer_bridge saves a layered map as <prefix>_layer_N.pgm/.yaml (one
nav2 trinary grid per layer, all on one canvas in the map frame) and <prefix>_layers.json,
which holds the path the car drove while mapping: its map-frame pose, IMU pitch and layer
at every scan. load_map("<prefix>_layers.json") builds a LayeredTrack from them.

A 2D map has no heights, so they come from that path. One lap is cut from it. Layer 0 is
taken as a flat floor; every trip off it climbs and descends back to it, so height is
pitch integrated over distance on each trip, with the trip's drift removed linearly.
Every grid node takes the height of the nearest lap sample on its layer. A layer's road
is what its map shows inside its walls near its part of the lap, plus a corridor along
the lap that the car drove, carried SEAM_OVERLAP past each seam so both layers meet there
at one height. See docs/layers.md.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter1d, label, median_filter
from scipy.spatial import cKDTree

from .layers import LayeredTrack, project_route

LAP_CLOSE = .5          # m: a lap ends where the path comes back this close to its start
CLOSE_BLEND = 3.        # m: the end of the lap is eased onto its start over this distance
CORRIDOR = .45          # m: half-width of road kept along the lap the car drove
SEAM_OVERLAP = 1.       # m: each layer's road runs this far past its seams
REACH = 2.              # m: no layer's road reaches farther than this from its part of the lap
WIDTH_WINDOW = 1.5      # m each way: road width where no wall was seen is a running median
FLAT_PITCH = np.radians(.5)  # a trip off the floor starts and ends where the car is this level
ROUTE_SPACING = .1      # m
PAD = 4                 # empty cells around the map canvas


def _read_layer(yaml_path):
    """nav2 map_server YAML and image -> free and occupied [x, y] grids, resolution, origin."""
    settings = {}
    for line in yaml_path.read_text().splitlines():
        key, _, value = line.partition(":")
        if value.strip():
            settings[key.strip()] = value.strip()
    with Image.open(yaml_path.parent / settings["image"]) as image:
        pixels = np.asarray(image.convert("L"), dtype=float)
    occupancy = pixels / 255 if settings.get("negate", "0") in ("1", "true") else (255 - pixels) / 255
    # Image rows run from high y down; grids index [x, y] from the origin corner.
    free = (occupancy < float(settings.get("free_thresh", .25)))[::-1].T
    occupied = (occupancy > float(settings.get("occupied_thresh", .65)))[::-1].T
    origin = [float(v) for v in settings["origin"].strip("[]").split(",")][:2]
    return free, occupied, float(settings["resolution"]), np.array(origin)


def _one_lap(xy, yaw, layer):
    """Indices of the first lap: until the path returns near its start, on its layer and heading."""
    gap = np.linalg.norm(xy - xy[0], axis=1)
    turn = np.abs(np.angle(np.exp(1j * (yaw - yaw[0]))))
    away = np.flatnonzero(gap > 2 * LAP_CLOSE)
    if layer[0] != 0:
        raise ValueError("Start mapping on the floor (layer 0)")
    if len(away):
        back = np.flatnonzero((np.arange(len(xy)) > away[0]) & (gap < LAP_CLOSE)
                              & (layer == layer[0]) & (turn < np.pi / 3))
        if len(back):
            leaves = np.flatnonzero((np.arange(len(xy)) > back[0]) & (gap >= LAP_CLOSE))
            stop = leaves[0] if len(leaves) else len(xy)
            return np.arange(back[0] + np.argmin(gap[back[0]:stop]))
    raise ValueError("The mapping path never comes back to where it started; drive one full lap")


def _heights(s, pitch, layer):
    """Path height: zero on the floor, integrated pitch on each trip off it, ending at zero."""
    z = np.zeros(len(s))
    level = np.abs(gaussian_filter1d(pitch, 5)) <= FLAT_PITCH
    up = np.r_[0, (layer > 0).astype(int), 0]
    for a, b in zip(np.flatnonzero(np.diff(up) == 1), np.flatnonzero(np.diff(up) == -1)):
        # The detector switches after the climb starts; the trip starts where the car was level.
        while a > 0 and not level[a - 1]:
            a -= 1
        while b < len(s) - 1 and not level[b]:
            b += 1
        if b >= len(s) - 1:
            raise ValueError("The lap ends off the floor; end mapping on layer 0")
        rise = np.r_[0, np.cumsum(np.diff(s[a:b + 1]) * np.tan(pitch[a:b]))]
        z[a:b + 1] = rise - rise[-1] * (s[a:b + 1] - s[a]) / (s[b] - s[a])
    return z


def _closed_resample(columns, s, spacing):
    """Columns sampled along a closed path (s = its arc length), evenly spaced including the closing gap."""
    total = s[-1] + np.linalg.norm(columns[-1, :2] - columns[0, :2])
    count = int(np.ceil(total / spacing))
    samples = np.linspace(0, total, count, endpoint=False)
    closed = np.vstack((columns, columns[:1]))
    return np.column_stack([np.interp(samples, np.r_[s, total], closed[:, k]) for k in range(closed.shape[1])])


def _stretch(route_layers, layer, samples):
    """Route samples on a layer, plus `samples` more each way past its seams (circularly)."""
    on = (route_layers == layer).astype(float)
    window = np.ones(2 * samples + 1)
    return np.convolve(np.r_[on[-samples:], on, on[:samples]], window, "valid") > 0


def _side_widths(xy, left, walls, origin, resolution):
    """[samples, 2]: how far the road reaches left and right of each route sample.

    Each is the distance to the first wall cell straight out to that side, up to REACH. A
    side with no wall in reach (a ramp foot, seen only from the other layer) borrows the
    running median of its neighbors along the route.
    """
    steps = np.arange(1, int(REACH / (resolution / 2)) + 1) * resolution / 2
    widths = np.empty((len(xy), 2))
    for k, direction in enumerate((left, -left)):
        probes = xy[:, None, :] + steps[None, :, None] * direction[:, None, :]
        cell = np.floor((probes - origin) / resolution).astype(int)
        inside = ((cell >= 0) & (cell < walls.shape)).all(axis=-1)
        cell = np.clip(cell, 0, np.array(walls.shape) - 1)
        hit = walls[cell[..., 0], cell[..., 1]] | ~inside
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        widths[:, k] = np.where(first >= 0, steps[first], np.nan)
    window = 2 * int(WIDTH_WINDOW / ROUTE_SPACING) + 1
    for k in range(2):
        known = np.isfinite(widths[:, k])
        if known.any():
            filled = np.where(known, widths[:, k], np.nanmedian(widths[:, k]))
            median = median_filter(filled, window, mode="wrap")
            widths[~known, k] = median[~known]
        else:
            widths[:, k] = REACH
    return np.clip(widths, CORRIDOR, REACH)


def load_layered_map(path, wall_height=.3):
    path = Path(path)
    saved = json.loads(path.read_text())
    grids = [_read_layer(path.parent / name) for name in saved["maps"]]
    resolution, origin = grids[0][2], grids[0][3]
    if any(g[0].shape != grids[0][0].shape or g[2] != resolution or not np.allclose(g[3], origin) for g in grids):
        raise ValueError("Layer maps must share one grid; save them with warptracer_bridge's export_maps")
    occupied = np.pad(np.stack([g[1] for g in grids]), ((0, 0), (PAD, PAD), (PAD, PAD)))
    origin = origin - PAD * resolution

    p = {key: np.asarray(value, dtype=float) for key, value in saved["path"].items()}
    xy, layer = np.column_stack((p["x"], p["y"])), p["layer"].astype(int)
    lap = _one_lap(xy, p["yaw"], layer)
    xy, pitch, layer = xy[lap], p["pitch"][lap], layer[lap]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    z = _heights(s, pitch, layer)
    # The car rarely comes back on exactly its starting line; ease the end of the lap onto
    # its start so the route closes without a kink.
    blend = np.clip((s - (s[-1] - CLOSE_BLEND)) / CLOSE_BLEND, 0, 1)
    xy = xy + (blend * blend * (3 - 2 * blend))[:, None] * (xy[0] - xy[-1])
    resampled = _closed_resample(np.column_stack((xy, z, layer)), s, ROUTE_SPACING)
    route = resampled[:, :3]
    route[:, :2] = gaussian_filter1d(route[:, :2], 1.5, axis=0, mode="wrap")
    route_layers = np.rint(resampled[:, 3]).astype(np.int32)

    nx, ny = occupied.shape[1:]
    nodes = origin + (np.stack(np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"), -1) + .5) * resolution
    points = nodes.reshape(-1, 2)
    overlap = int(np.ceil(SEAM_OVERLAP / ROUTE_SPACING))
    tangent = np.roll(route[:, :2], -1, axis=0) - np.roll(route[:, :2], 1, axis=0)
    left = np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.linalg.norm(tangent, axis=1)[:, None]
    heights, roads = [], []
    for n in range(len(grids)):
        if not (route_layers == n).any():
            raise ValueError(f"The lap never drives on layer {n}")
        walls = binary_dilation(occupied[n])  # sealing small gaps in mapped walls
        stretch = np.flatnonzero(_stretch(route_layers, n, overlap))
        width = _side_widths(route[:, :2], left, walls, origin, resolution)
        distance = project_route(points, route[:, :2], route[:, 2], stretch)[0].reshape(nx, ny)
        nearest = stretch[cKDTree(route[stretch, :2]).query(points)[1]]
        side = ((points - route[nearest, :2]) * left[nearest]).sum(axis=1) < 0
        reach = width[nearest, side.astype(int)].reshape(nx, ny)
        # Heights follow the route farther, so they still match wherever two layers' roads meet.
        wide = np.flatnonzero(_stretch(route_layers, n, overlap + int(REACH / ROUTE_SPACING)))
        heights.append(project_route(points, route[:, :2], route[:, 2], wide)[1].reshape(nx, ny))
        # Unseen cells are road up to the walls on their side of the lap.
        corridor = distance < CORRIDOR
        labels, _ = label(corridor | (distance < reach) & ~walls)
        road = np.isin(labels, np.unique(labels[corridor]))
        road[[0, -1], :] = road[:, [0, -1]] = False
        roads.append(road)
    name = path.name.removesuffix("_layers.json") or path.stem
    return LayeredTrack(np.stack(heights), np.stack(roads), resolution, origin, route, route_layers,
                        wall_height=wall_height, name=name)
