import os
import json
import gzip
import math
import base64
import time

from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely as sh

from shapely.geometry import LineString
from shapely.strtree import STRtree
from pyproj import Transformer
from tqdm import tqdm
from mapbox_vector_tile import decode
from mapbox_vector_tile.Mapbox import vector_tile_pb2

# ================= SETTINGS =================

WORK = Path(".road_rebuild")
SOURCE = Path("tiles_zoom14")
OLD_TILES = Path("tiles")
OUTPUT = Path("traffic_mvt_zoom14_60days")

HOURS = 1440
MATCH_DISTANCE = 10
MAX_ANGLE = 30
SEED = 42

rng = np.random.default_rng(SEED)
t0 = time.perf_counter()

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists"
    )

index = json.loads(
    (SOURCE / "index.json").read_text()
)

lengths = {
    int(z): int(length)
    for z, length in index["segment_lengths_m"].items()
}

# ================= LATEST REAL TRAFFIC =================

print("\n[1/7] Loading latest real traffic")

snapshots = sorted(
    Path("traffic_history").glob("*.parquet")
)

if not snapshots:
    raise FileNotFoundError("No traffic snapshots found")

snapshot = snapshots[-1]
timestamp = snapshot.stem

latest_time = datetime.strptime(
    timestamp, "%Y-%m-%d_%H"
).replace(tzinfo=timezone.utc)

df = pd.read_parquet(
    snapshot,
    columns=["segment_id", "traffic"]
)

df = df[df["traffic"].isin([1, 2, 3, 4])]

if not df["segment_id"].is_unique:
    raise ValueError("Duplicate traffic segment IDs")

lookup = dict(zip(
    df.segment_id.astype(int),
    df.traffic.astype(int)
))

print("Timestamp:", timestamp)
print(f"Observed segments: {len(lookup):,}")

# ================= OLD ROAD GEOMETRY =================

print("\n[2/7] Retrieving observed road geometries")

# Prefer original full-precision 10m geometries.
# Otherwise reconstruct geometry from old vector tiles.

old_parquet = Path(os.environ.get(
    "OLD_ROADS",
    "data/tehran_roads_10m.parquet"
))

if old_parquet.exists():

    old = gpd.read_parquet(old_parquet)

    old = old[
        old.segment_id.isin(lookup)
    ].to_crs(32639)

    old_ids = old.segment_id.to_numpy(
        dtype=np.int64
    )

    old_geoms = np.asarray(old.geometry.values)

    old_osm = (
        old.osm_id.to_numpy(dtype=np.int64)
        if "osm_id" in old.columns
        else np.full(len(old), -1, dtype=np.int64)
    )

else:

    print("Original Parquet unavailable.")
    print("Recovering geometries from old vector tiles.")

    to_utm = Transformer.from_crs(
        3857, 32639, always_xy=True
    )

    world = 20037508.342789244

    zooms = sorted(
        [
            int(p.name)
            for p in OLD_TILES.iterdir()
            if p.is_dir() and p.name.isdigit()
        ],
        reverse=True
    )

    recovered = {}
    missing = set(lookup)

    for z in zooms:

        if z < 13 or not missing:
            break

        best = {}

        paths = list(
            (OLD_TILES / str(z)).rglob("*.pbf")
        )

        width = 2 * world / 2**z

        for path in tqdm(
            paths,
            desc=f"Recovering z{z} geometry"
        ):

            raw = path.read_bytes()

            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)

            layers = decode(
                raw,
                default_options={
                    "y_coord_down": True
                }
            )

            layer = layers.get("roads")

            if not layer:
                continue

            extent = layer["extent"]
            x = int(path.parent.name)
            y = int(path.stem)

            for feature in layer["features"]:

                properties = feature["properties"]

                sid = int(properties.get(
                    "segment_id",
                    feature.get("id", -1)
                ))

                if sid not in missing:
                    continue

                geometry = feature["geometry"]

                if geometry["type"] == "LineString":
                    parts = [geometry["coordinates"]]

                elif geometry["type"] == "MultiLineString":
                    parts = geometry["coordinates"]

                else:
                    continue

                for part in parts:

                    if len(part) < 2:
                        continue

                    coords = np.asarray(
                        part, dtype=np.float64
                    )

                    size = np.linalg.norm(
                        np.diff(coords, axis=0),
                        axis=1
                    ).sum()

                    if size <= 0:
                        continue

                    previous = best.get(sid)

                    if previous and size <= previous[0]:
                        continue

                    mx = -world + (
                        x + coords[:, 0] / extent
                    ) * width

                    my = world - (
                        y + coords[:, 1] / extent
                    ) * width

                    ux, uy = to_utm.transform(mx, my)

                    line = LineString(
                        np.column_stack([ux, uy])
                    )

                    osm_id = int(properties.get(
                        "osm_id", -1
                    ))

                    best[sid] = (size, line, osm_id)

        recovered.update(best)
        missing.difference_update(best)

        print(
            f"Recovered: {len(recovered):,}; "
            f"missing: {len(missing):,}"
        )

    old_ids = np.array(
        sorted(recovered), dtype=np.int64
    )

    old_geoms = np.array([
        recovered[int(sid)][1]
        for sid in old_ids
    ], dtype=object)

    old_osm = np.array([
        recovered[int(sid)][2]
        for sid in old_ids
    ], dtype=np.int64)

if not len(old_ids):
    raise RuntimeError("No old road geometries recovered")

real_state = np.array([
    lookup[int(sid)]
    for sid in old_ids
], dtype=np.int8)

valid = sh.length(old_geoms) > 0

old_ids = old_ids[valid]
old_geoms = old_geoms[valid]
old_osm = old_osm[valid]
real_state = real_state[valid]

print(f"Recovered geometries: {len(old_ids):,}")

# ================= SPATIAL MATCHING =================

print("\n[3/7] Matching to new OSM road geometries")

roads = gpd.read_parquet(
    WORK / "tehran_roads_original.parquet"
).to_crs(32639)

roads = roads[
    roads.minzoom <= 14
].reset_index(drop=True)

new_geoms = np.asarray(roads.geometry.values)
new_osm = roads.osm_id.to_numpy(dtype=np.int64)
new_parts = roads.part_id.to_numpy(dtype=np.int64)
new_minzoom = roads.minzoom.to_numpy()

tree = STRtree(new_geoms)

matched_road = np.full(
    len(old_ids), -1, dtype=np.int64
)

matched_measure = np.zeros(
    len(old_ids), dtype=np.float64
)

cos_limit = np.cos(np.deg2rad(MAX_ANGLE))

for start in tqdm(
    range(0, len(old_ids), 20000),
    desc="Spatial matching"
):

    end = min(start + 20000, len(old_ids))
    old_batch = old_geoms[start:end]

    midpoints = sh.line_interpolate_point(
        old_batch, 0.5, normalized=True
    )

    starts = sh.get_point(old_batch, 0)
    ends = sh.get_point(old_batch, -1)

    src, dst = tree.query(
        midpoints,
        predicate="dwithin",
        distance=MATCH_DISTANCE
    )

    if not len(src):
        continue

    candidates = new_geoms[dst]

    distance = sh.distance(
        midpoints[src], candidates
    )

    position = sh.line_locate_point(
        candidates, midpoints[src]
    )

    road_lengths = sh.length(candidates)

    a = sh.line_interpolate_point(
        candidates,
        np.maximum(0, position - 4)
    )

    b = sh.line_interpolate_point(
        candidates,
        np.minimum(road_lengths, position + 4)
    )

    dx1 = sh.get_x(ends[src]) - sh.get_x(starts[src])
    dy1 = sh.get_y(ends[src]) - sh.get_y(starts[src])

    dx2 = sh.get_x(b) - sh.get_x(a)
    dy2 = sh.get_y(b) - sh.get_y(a)

    denominator = (
        np.hypot(dx1, dy1) *
        np.hypot(dx2, dy2)
    )

    alignment = np.abs(
        dx1 * dx2 + dy1 * dy2
    ) / np.maximum(denominator, 1e-12)

    endpoint_distance = np.maximum(
        sh.distance(starts[src], candidates),
        sh.distance(ends[src], candidates)
    )

    good = (
        (alignment >= cos_limit) &
        (endpoint_distance <= 12)
    )

    src = src[good]
    dst = dst[good]
    position = position[good]

    score = (
        distance[good] +
        5 * (1 - alignment[good])
    )

    # Prefer identical OSM way IDs when available.
    same_way = (
        old_osm[start + src] == new_osm[dst]
    )

    score[same_way] -= 20

    if not len(src):
        continue

    order = np.lexsort((score, src))

    src = src[order]
    dst = dst[order]
    position = position[order]
    score = score[order]

    first = np.r_[
        True, src[1:] != src[:-1]
    ]

    winners = np.flatnonzero(first)

    # Reject ambiguous matches to nearby different ways.
    following = winners + 1

    safe_following = np.minimum(
        following, len(src) - 1
    )

    ambiguous = (
        (following < len(src)) &
        (src[safe_following] == src[winners]) &
        (new_osm[dst[safe_following]] !=
         new_osm[dst[winners]]) &
        ((score[safe_following] -
          score[winners]) < 0.5)
    )

    winners = winners[~ambiguous]

    matched_road[start + src[winners]] = dst[winners]

    matched_measure[start + src[winners]] = (
        position[winners]
    )

valid = matched_road >= 0

road_idx = matched_road[valid]
measure = matched_measure[valid]
state = real_state[valid].copy()

if not len(state):
    raise RuntimeError("No valid spatial matches")

# Avoid assigning a midpoint at the final endpoint
# to a nonexistent next segment.
measure = np.minimum(
    measure,
    np.maximum(
        sh.length(new_geoms[road_idx]) - 1e-8,
        0
    )
)

print(f"Successfully matched: {len(state):,}")
print(
    f"Overall recovery and matching rate: "
    f"{100 * len(state) / len(lookup):.2f}%"
)

# ================= ZOOM AGGREGATION =================

print("\n[4/7] Preparing aggregation at each zoom")

groups = {}

for z, length in lengths.items():

    visible = np.flatnonzero(
        new_minzoom[road_idx] <= z
    )

    rid = road_idx[visible]

    bins = np.floor(
        measure[visible] / length
    ).astype(np.int64)

    keys = (rid << 32) | bins

    unique_keys, inverse = np.unique(
        keys, return_inverse=True
    )

    count = len(unique_keys)

    weights = np.bincount(
        inverse, minlength=count
    )

    packed = np.zeros(
        (count, HOURS // 4),
        dtype=np.uint8
    )

    groups[z] = {
        "visible": visible,
        "inverse": inverse,
        "weights": weights,
        "keys": unique_keys,
        "packed": packed,
    }

    print(
        f"Zoom {z}: "
        f"{count:,} observed aggregated segments"
    )

# ================= SYNTHETIC HOURLY TRAFFIC =================

print("\n[5/7] Simulating 1,440 hourly observations")

tehran = ZoneInfo("Asia/Tehran")

times = [
    (latest_time - timedelta(hours=k))
    .astimezone(tehran)
    for k in range(HOURS)
]

hours = np.array([t.hour for t in times])
days = np.array([t.weekday() for t in times])

morning = 1.45 * np.exp(
    -0.5 * ((hours - 8) / 2)**2
)

evening = 1.55 * np.exp(
    -0.5 * ((hours - 18) / 2.5)**2
)

midday = 0.45 * np.exp(
    -0.5 * ((hours - 13) / 3)**2
)

weekly = np.ones(HOURS)
weekly[days == 3] = 0.80
weekly[days == 4] = 0.45

profile = (
    -0.65 +
    weekly * (morning + evening + midday)
).astype(np.float32)

baseline = (
    1.65 +
    0.65 * (state.astype(np.float32) - 1.65)
    - profile[0]
)

noise = np.zeros(
    len(state), dtype=np.float32
)

for hour in tqdm(
    range(HOURS),
    desc="Simulating and aggregating"
):

    # Hour zero is the latest actual observation.
    if hour > 0:

        noise = (
            0.90 * noise +
            0.18 * rng.standard_normal(
                len(state), dtype=np.float32
            )
        )

        target = np.clip(
            np.rint(
                baseline + profile[hour] + noise
            ),
            1, 4
        ).astype(np.int8)

        change = np.sign(target - state)

        move = (
            rng.random(
                len(state), dtype=np.float32
            ) < 0.45
        )

        # Change by at most one category per hour.
        state += change * move

    for z, group in groups.items():

        totals = np.bincount(
            group["inverse"],
            weights=state[group["visible"]],
            minlength=len(group["weights"])
        )

        # Aggregate by mean traffic category,
        # rounded to the nearest integer.
        traffic = np.floor(
            totals / group["weights"] + 0.5
        ).astype(np.uint8)

        if hour == 0:
            group["latest"] = traffic.copy()

        group["packed"][:, hour // 4] |= (
            (traffic - 1) << (2 * (hour % 4))
        )

# ================= MAP HISTORIES TO NEW IDs =================

print("\n[6/7] Associating histories with new segment IDs")

for z, group in groups.items():

    spatial_lookup = {}

    for i, key in enumerate(group["keys"]):

        rid = int(key >> 32)
        bin_id = int(key & 0xffffffff)

        spatial_lookup[(
            int(new_osm[rid]),
            int(new_parts[rid]),
            bin_id
        )] = i

    histories = {}

    geojson = WORK / f"roads_z{z}.geojsonl"

    with geojson.open() as f:

        for line in tqdm(
            f, desc=f"Associating zoom {z}"
        ):

            feature = json.loads(line)
            p = feature["properties"]

            key = (
                int(p["osm_id"]),
                int(p["part_id"]),
                int(round(
                    p["start_m"] / lengths[z]
                ))
            )

            i = spatial_lookup.get(key)

            if i is None:
                continue

            sid = int(p["segment_id"])

            histories[sid] = (
                int(group["latest"][i]),
                base64.b64encode(
                    group["packed"][i]
                ).decode("ascii")
            )

    group["histories"] = histories

    print(
        f"Zoom {z}: "
        f"{len(histories):,} segments with history"
    )

    if len(histories) != len(group["keys"]):
        raise RuntimeError(
            f"Zoom {z}: not all histories "
            "mapped to generated segment IDs"
        )

# ================= BUILD TRAFFIC TILES =================

print("\n[7/7] Building traffic-only vector tiles")

OUTPUT.mkdir()

available = []
stats = []

for z, group in groups.items():

    histories = group["histories"]

    maximum = 0
    maximum_gzip = 0
    maximum_features = 0
    total = 0
    total_gzip = 0
    tile_count = 0

    paths = sorted(
        (SOURCE / str(z)).rglob("*.pbf")
    )

    for path in tqdm(
        paths, desc=f"Building zoom {z}"
    ):

        raw = path.read_bytes()

        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)

        original = vector_tile_pb2.tile()
        original.ParseFromString(raw)

        updated = vector_tile_pb2.tile()

        n = 0

        for layer in original.layers:

            if layer.name != "roads":
                continue

            new_layer = updated.layers.add()

            new_layer.name = "roads"
            new_layer.version = layer.version
            new_layer.extent = layer.extent

            new_layer.keys.extend([
                "segment_id",
                "traffic",
                "history"
            ])

            for value in range(1, 5):
                new_layer.values.add().uint_value = value

            history_indices = {}
            id_indices = {}

            for feature in layer.features:

                sid = int(feature.id)

                history = histories.get(sid)

                if history is None:
                    continue

                traffic, encoded = history

                if sid not in id_indices:

                    id_indices[sid] = len(
                        new_layer.values
                    )

                    new_layer.values.add().uint_value = sid

                if encoded not in history_indices:

                    history_indices[encoded] = len(
                        new_layer.values
                    )

                    new_layer.values.add().string_value = encoded

                new_feature = new_layer.features.add()
                new_feature.CopyFrom(feature)
                new_feature.ClearField("tags")

                new_feature.tags.extend([
                    0, id_indices[sid],
                    1, traffic - 1,
                    2, history_indices[encoded]
                ])

                n += 1

        if not n:
            continue

        relative = path.relative_to(SOURCE)
        destination = OUTPUT / relative

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        data = updated.SerializeToString()
        destination.write_bytes(data)

        compressed_size = len(
            gzip.compress(data, compresslevel=3)
        )

        maximum = max(maximum, len(data))
        maximum_gzip = max(
            maximum_gzip, compressed_size
        )

        maximum_features = max(maximum_features, n)

        total += len(data)
        total_gzip += compressed_size
        tile_count += 1

        available.append(
            relative.with_suffix("").as_posix()
        )

    if histories and tile_count == 0:
        raise RuntimeError(
            f"Zoom {z}: histories exist but "
            "no matching tile features found"
        )

    stats.append({
        "zoom": z,
        "segment_length_m": lengths[z],
        "observed_segments": len(histories),
        "tiles": tile_count,
        "max_features": maximum_features,
        "max_bytes": maximum,
        "max_gzip_bytes": maximum_gzip,
        "total_bytes": total,
        "total_gzip_bytes": total_gzip,
    })

# ================= METADATA =================

index.update({
    "timestamp": timestamp,
    "synthetic": True,
    "latest_observation_real": True,
    "history_hours": HOURS,
    "history_order": "newest_to_oldest",
    "history_encoding": "base64+2bit",
    "history_timezone": "UTC",
    "aggregation": "rounded_mean",
    "tiles": sorted(available),
})

(OUTPUT / "index.json").write_text(
    json.dumps(index, separators=(",", ":"))
)

(OUTPUT / "statistics.json").write_text(
    json.dumps(stats, indent=2)
)

(OUTPUT / "empty.pbf").write_bytes(
    (SOURCE / "empty.pbf").read_bytes()
)

# ================= FINAL RESULTS =================

print("\n========== ACTUAL HISTORICAL TILE SIZES ==========")

print(
    f"{'Zoom':>4} "
    f"{'Length':>8} "
    f"{'Observed':>12} "
    f"{'Max feat.':>10} "
    f"{'Max MB':>10} "
    f"{'GZIP MB':>10} "
    f"{'Total MB':>10}"
)

print("-" * 85)

for r in stats:

    print(
        f"{r['zoom']:>4} "
        f"{r['segment_length_m']:>8,} "
        f"{r['observed_segments']:>12,} "
        f"{r['max_features']:>10,} "
        f"{r['max_bytes']/1024**2:>10.3f} "
        f"{r['max_gzip_bytes']/1024**2:>10.3f} "
        f"{r['total_bytes']/1024**2:>10.3f}"
    )

print(
    f"\nTotal historical tiles: "
    f"{sum(r['total_bytes'] for r in stats)/1024**2:,.2f} MB"
)

print(
    f"Total GZIP size: "
    f"{sum(r['total_gzip_bytes'] for r in stats)/1024**2:,.2f} MB"
)

print(f"Number of tiles: {len(available):,}")
print(f"Output: {OUTPUT}")
print(f"Execution time: {(time.perf_counter()-t0)/60:.2f} minutes")

