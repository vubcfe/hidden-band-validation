"""Block rectangles (lon/lat) per split for the study-area figure. python3 -I make_map_data.py
Blocks are 5120 m squares indexed r<row>c<col> from the north-west corner of each region's bbox in UTM 48N
(configs/regions.yaml of the patch pipeline); positions are approximate (origin snapped to the bbox corner)."""
import collections
import json
from pathlib import Path

import h5py
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
BBOX = {"dakha_coffee": [107.80, 14.38, 108.10, 14.68], "mekong_rice": [105.15, 10.25, 105.45, 10.55],
        "tayninh_mixed": [106.00, 11.20, 106.30, 11.50]}
fwd = Transformer.from_crs(4326, 32648, always_xy=True)
inv = Transformer.from_crs(32648, 4326, always_xy=True)
f = h5py.File(HERE.parent / "hbv" / "data_cache" / "hb_data.h5", "r")
out = []
counts = collections.Counter()
for split in ("train", "val", "test", "test_ood"):
    units = collections.Counter(x.decode() for x in f[f"{split}/unit"][:])
    for u, n in units.items():
        reg, blk = u.split(":")
        r, c = int(blk[1:4]), int(blk[5:8])
        x0, y1 = fwd.transform(BBOX[reg][0], BBOX[reg][3])
        xs = [x0 + c * 5120, x0 + (c + 1) * 5120]
        ys = [y1 - (r + 1) * 5120, y1 - r * 5120]
        ring = [inv.transform(x, y) for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]))]
        out.append(dict(region=reg, block=blk, split=split, patches=n, ring=ring))
        counts[(reg, split)] += n
json.dump(dict(bbox=BBOX, blocks=out), open(HERE / "mapdata" / "blocks.json", "w"))
print(len(out), "blocks;", dict(counts))
