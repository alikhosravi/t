import gzip
import json
import math
import shutil
import pandas as pd

from pathlib import Path
from tqdm import tqdm
from mapbox_vector_tile.Mapbox import vector_tile_pb2

# ================= SETTINGS =================

SOURCE = Path("tiles")
OUTPUT = Path("traffic_mvt")
STAGING = Path("traffic_mvt.tmp")

# Select the newest hourly observation
files = sorted(Path("traffic_history").glob("*.parquet"))

if not files:
    raise FileNotFoundError("No traffic Parquet files found")

snapshot = files[-1]
timestamp = snapshot.stem

print(f"Traffic timestamp: {timestamp}")

# ================= LOAD TRAFFIC =================

df = pd.read_parquet(
    snapshot,
    columns=["segment_id", "traffic"]
)

df = df[df["traffic"].isin([1, 2, 3, 4])]

if not df["segment_id"].is_unique:
    raise ValueError("Duplicate segment IDs")

lookup = dict(zip(
    df["segment_id"].astype(int),
    df["traffic"].astype(int)
))

print(f"Matched segments: {len(lookup):,}")

# ================= PREPARE OUTPUT =================

if STAGING.exists():
    shutil.rmtree(STAGING)

STAGING.mkdir()

files = sorted(SOURCE.rglob("*.pbf"))

if not files:
    raise FileNotFoundError("No geometry tiles found")

coordinates = [
    tuple(map(int, p.relative_to(SOURCE)
              .with_suffix("").parts))
    for p in files
]

minzoom = min(z for z, x, y in coordinates)
maxzoom = max(z for z, x, y in coordinates)

available = []
total_features = 0
total_bytes = 0

# ================= UPDATE VECTOR TILES =================

for path in tqdm(files, desc="Embedding traffic"):

    raw = path.read_bytes()

    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)

    original = vector_tile_pb2.tile()
    original.ParseFromString(raw)

    updated = vector_tile_pb2.tile()

    tile_features = 0

    for layer in original.layers:

        if layer.name != "roads":
            continue

        new_layer = updated.layers.add()

        new_layer.name = layer.name
        new_layer.version = layer.version
        new_layer.extent = layer.extent

        new_layer.keys.extend(["segment_id", "traffic"])

        # Reuse four traffic attribute values
        for value in range(1, 5):
            new_layer.values.add().uint_value = value

        id_indices = {}

        for feature in layer.features:

            sid = feature.id
            traffic = lookup.get(sid)

            # Completely exclude unmatched segments
            if traffic is None:
                continue

            if sid not in id_indices:

                id_indices[sid] = len(new_layer.values)
                new_layer.values.add().uint_value = sid

            new_feature = new_layer.features.add()

            # Preserve original geometry and feature ID
            new_feature.CopyFrom(feature)

            new_feature.ClearField("tags")

            new_feature.tags.extend([
                0, id_indices[sid],
                1, traffic - 1
            ])

            tile_features += 1

    # Do not publish empty traffic tiles
    if tile_features == 0:
        continue

    relative = path.relative_to(SOURCE)
    output = STAGING / relative

    output.parent.mkdir(parents=True, exist_ok=True)

    data = updated.SerializeToString()
    output.write_bytes(data)

    available.append(
        relative.with_suffix("").as_posix()
    )

    total_features += tile_features
    total_bytes += len(data)

# ================= EMPTY TILE =================

empty = vector_tile_pb2.tile()
layer = empty.layers.add()
layer.name = "roads"
layer.version = 2
layer.extent = 4096

(STAGING / "empty.pbf").write_bytes(
    empty.SerializeToString()
)

# ================= TILE INDEX =================

xs = [x for z, x, y in coordinates if z == maxzoom]
ys = [y for z, x, y in coordinates if z == maxzoom]

def lon(x):
    return x / 2**maxzoom * 360 - 180

def lat(y):
    return math.degrees(math.atan(
        math.sinh(math.pi * (1 - 2*y/2**maxzoom))
    ))

index = {
    "timestamp": timestamp,
    "minzoom": minzoom,
    "maxzoom": maxzoom,
    "bounds": [
        lon(min(xs)),
        lat(max(ys) + 1),
        lon(max(xs) + 1),
        lat(min(ys))
    ],
    "tiles": available
}

(STAGING / "index.json").write_text(
    json.dumps(index, separators=(",", ":"))
)

# Replace previous traffic tiles
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

STAGING.rename(OUTPUT)

print(f"\nTraffic tiles: {len(available):,}")
print(f"Total feature occurrences: {total_features:,}")
print(f"Total size: {total_bytes / 1024**2:.2f} MB")
print("Finished.")
