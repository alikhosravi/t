import gzip
import json
import struct
import tempfile
import subprocess
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from tqdm import tqdm
from mapbox_vector_tile.Mapbox import vector_tile_pb2

# ===================== SETTINGS =====================

TILES = Path("tiles")
TRAFFIC = Path("traffic")
HISTORY = Path("traffic_history")
CACHE = Path(".traffic-cache")

MAX_HOURS = 1440
HOUR_BATCH = 64

TRAFFIC.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

# ===================== AVAILABLE TRAFFIC DATA =====================

snapshots = {}

for path in HISTORY.glob("*.parquet"):

    timestamp = datetime.strptime(
        path.stem, "%Y-%m-%d_%H"
    ).replace(tzinfo=timezone.utc)

    hour = int(timestamp.timestamp() // 3600)

    snapshots[hour] = path

if not snapshots:
    raise SystemExit(
        "Upload the traffic Parquet file to traffic_history/ first."
    )

last_hour = max(snapshots)
first_hour = max(min(snapshots), last_hour - MAX_HOURS + 1)
hours = last_hour - first_hour + 1

# ===================== CACHE TILE SEGMENT IDS =====================

index_file = CACHE / "tile_index.npz"

tile_version = subprocess.check_output(
    ["git", "rev-parse", "HEAD:tiles"],
    text=True
).strip()

rebuild = True

if index_file.exists():
    with np.load(index_file, allow_pickle=False) as cached:
        rebuild = cached["version"].item() != tile_version

if rebuild:

    paths = []
    all_ids = []
    offsets = [0]

    files = sorted(TILES.rglob("*.pbf"))

    if not files:
        raise SystemExit("No geometry tiles found.")

    for path in tqdm(files, desc="Indexing geometry tiles"):

        raw = path.read_bytes()

        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)

        tile = vector_tile_pb2.tile()
        tile.ParseFromString(raw)

        ids = np.unique(np.fromiter(
            (
                feature.id
                for layer in tile.layers
                if layer.name == "roads"
                for feature in layer.features
            ),
            dtype=np.uint32
        ))

        if np.any(ids == 0):
            raise ValueError(f"Missing segment ID: {path}")

        paths.append(str(path.relative_to(TILES)))
        all_ids.append(ids)
        offsets.append(offsets[-1] + len(ids))

    np.savez(
        index_file,
        version=tile_version,
        paths=np.array(paths),
        ids=np.concatenate(all_ids),
        offsets=np.array(offsets, dtype=np.int64)
    )

with np.load(index_file, allow_pickle=False) as index:

    paths = index["paths"]
    all_ids = index["ids"]
    offsets = index["offsets"]

max_id = int(all_ids.max())

print(f"Geometry tiles: {len(paths):,}")
print(f"History hours: {hours:,}")

# ===================== PREPARE TRAFFIC VALUES =====================

with tempfile.TemporaryDirectory() as tmp:

    # Disk-backed array to avoid excessive RAM consumption
    history = np.memmap(
        Path(tmp) / "history.dat",
        dtype=np.uint8,
        mode="w+",
        shape=(hours, max_id + 1)
    )

    history[:] = 0

    for hour, path in tqdm(
        sorted(snapshots.items()),
        desc="Loading hourly traffic"
    ):

        if hour < first_hour:
            continue

        df = pd.read_parquet(
            path,
            columns=["segment_id", "traffic"]
        ).dropna(subset=["traffic"])

        ids = df["segment_id"].to_numpy(dtype=np.int64)
        values = df["traffic"].to_numpy()

        if np.any(ids <= 0) or not df["segment_id"].is_unique:
            raise ValueError(f"Invalid segment IDs: {path}")

        if not np.all(np.isin(values, [1, 2, 3, 4])):
            raise ValueError(f"Invalid traffic values: {path}")

        keep = ids <= max_id

        history[
            hour - first_hour,
            ids[keep]
        ] = values[keep].astype(np.uint8)

    # ===================== BUILD TRAFFIC TILES =====================

    for i, relative_path in enumerate(
        tqdm(paths, desc="Building traffic tiles")
    ):

        ids = all_ids[offsets[i]:offsets[i + 1]]
        n = len(ids)

        output = (
            TRAFFIC / str(relative_path)
        ).with_suffix(".bin")

        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, "wb") as raw:

            with gzip.GzipFile(
                filename="",
                fileobj=raw,
                mode="wb",
                compresslevel=3,
                mtime=0
            ) as f:

                # Binary header
                f.write(struct.pack(
                    "<4sIII",
                    b"TRF1",
                    n,
                    hours,
                    first_hour
                ))

                # Fixed segment IDs
                f.write(ids.astype("<u4").tobytes())

                # Compact 3-bit traffic encoding
                for start in range(0, hours, HOUR_BATCH):

                    values = history[
                        start:start + HOUR_BATCH,
                        ids
                    ]

                    packed = np.stack([
                        np.packbits(
                            (values & 1) != 0,
                            axis=1,
                            bitorder="little"
                        ),
                        np.packbits(
                            (values & 2) != 0,
                            axis=1,
                            bitorder="little"
                        ),
                        np.packbits(
                            (values & 4) != 0,
                            axis=1,
                            bitorder="little"
                        )
                    ], axis=1)

                    f.write(packed.tobytes())

    del history

# ===================== MANIFEST =====================

def timestamp(hour):
    return datetime.fromtimestamp(
        hour * 3600, tz=timezone.utc
    ).strftime("%Y-%m-%d_%H")

manifest = {
    "first_timestamp": timestamp(first_hour),
    "last_timestamp": timestamp(last_hour),
    "timezone": "UTC",
    "hours": hours,
    "maximum_hours": MAX_HOURS,
    "available_timestamps": [
        timestamp(h)
        for h in sorted(snapshots)
        if h >= first_hour
    ],
    "encoding": "gzip+3bit_bitplanes",
    "null_value": 0,
    "tile_url": "traffic/{z}/{x}/{y}.bin",
    "geometry_version": tile_version
}

(TRAFFIC / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

# ===================== STORAGE STATISTICS =====================

geometry_size = sum(
    p.stat().st_size for p in TILES.rglob("*.pbf")
)

traffic_size = sum(
    p.stat().st_size for p in TRAFFIC.rglob("*.bin")
)

print(f"\nGeometry size: {geometry_size / 1024**2:.2f} MB")
print(f"Traffic size: {traffic_size / 1024**2:.2f} MB")
print(f"Combined size: {(geometry_size + traffic_size) / 1024**2:.2f} MB")

if geometry_size + traffic_size >= 1_000_000_000:
    raise SystemExit("Combined tiles exceed GitHub Pages size limit.")

print("\nTraffic tiles generated successfully.")
