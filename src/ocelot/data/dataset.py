"""OCELOT 2023 dataset.

OcelotDataset(split, task, cfg_data, augment) with task in {"cell", "tissue", "pair"}.
Returned dict (keys depend on task):
    cell_img     float [3, H, W] (normalized)
    cell_mask    long  [H, W]  disk seg map (0 bg, 1 TC, 2 BC)
    cell_points  long  [N, 3]  (x, y, internal cls) in the returned image's coords (list after collate)
    tissue_img   float [3, H, W]
    tissue_mask  long  [H, W]  (0 BG, 1 CA, 255 ignore)
    offset       float [2]     relative center (cx, cy) of the cell FoV inside the tissue patch
    meta         dict  {id, organ}
"pair" mode (Phase 2) applies the SAME geometric transform to cell and tissue and transforms the offset;
it does no random crop (full 1024 for both).
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ocelot.data import labels as L
from ocelot.data import stain as ST
from ocelot.data import transforms as TR
from ocelot.utils import resolve

SPLITS = ("train", "val", "test")
TASKS = ("cell", "tissue", "pair")


def read_cell_csv(path):
    txt = Path(path).read_text().strip()
    if not txt:
        return np.zeros((0, 3), dtype=np.int64)
    pts = np.array([[int(v) for v in line.split(",")] for line in txt.splitlines()], dtype=np.int64)
    pts[:, 2] = L.cell_raw_to_internal(pts[:, 2])
    return pts


def norm_stats(cfg_data, kind):
    name = cfg_data.get("norm", "train")
    if name == "image_root":  # Stream B-3: train mean/std of the normalized copy, written by stain_normalize.py
        s = json.loads((resolve(cfg_data["image_root"]) / "macenko.json").read_text())[f"train_{kind}_norm_stats"]
        return s["mean"], s["std"]
    key = f"train_{kind}" if name == "train" else name
    s = cfg_data["norm_stats"][key]
    return s["mean"], s["std"]


class OcelotDataset(Dataset):
    def __init__(self, split, task, cfg_data, augment=False, allow_test=False, ids=None):
        assert split in SPLITS and task in TASKS, (split, task)
        if split == "test" and not allow_test:
            raise RuntimeError("Test split is locked. Pass allow_test=True (CLI: --allow-test) only for the "
                               "final, pre-registered evaluation.")
        self.split, self.task, self.cfg, self.augment = split, task, cfg_data, augment
        self.root = resolve(cfg_data["root"])
        # Stream B-3: images may be read from a stain-normalized copy (scripts/stain_normalize.py);
        # annotations and metadata always come from `root`.
        self.img_root = resolve(cfg_data["image_root"]) if cfg_data.get("image_root") else self.root
        meta = json.loads((self.root / "metadata.json").read_text())["sample_pairs"]
        all_ids = sorted(p.stem for p in (self.root / f"images/{split}/cell").glob("*.jpg"))
        self.ids = list(ids) if ids is not None else all_ids
        self.meta = {i: meta[i] for i in self.ids}
        self.radius = cfg_data["cell_disk_radius"]
        self.crop = cfg_data.get("crop_size") if augment and task != "pair" else None
        self.color = TR.ColorAug(cfg_data.get("aug", {})) if augment else None
        stain = {k: ST.StainAug(cfg_data.get("aug", {}), k) for k in ("cell", "tissue")} if augment else {}
        self.stain = {k: v for k, v in stain.items() if v.enabled}   # Stream B-2 (HED / RandStainNA)
        self.norm = {k: norm_stats(cfg_data, k) for k in ("cell", "tissue")}

    def __len__(self):
        return len(self.ids)

    def _img(self, kind, i):
        return np.array(Image.open(self.img_root / f"images/{self.split}/{kind}/{i}.jpg").convert("RGB"))

    def _finish_img(self, img, kind, rng):
        if kind in self.stain:          # on uint8 RGB, after geometry + crop (cheaper on the 512 crop)
            img = self.stain[kind](img, rng)
        x = TR.to_tensor(img)
        if self.color is not None:
            x = self.color(x, rng)
        return TR.normalize(x, *self.norm[kind])

    def __getitem__(self, idx):
        i = self.ids[idx]
        m = self.meta[i]
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        g = TR.sample_geom(rng, self.cfg.get("aug", {})) if self.augment else {"hflip": False, "vflip": False, "k": 0}
        out = {"meta": {"id": i, "organ": m["organ"]}}

        if self.task in ("cell", "pair"):
            img = self._img("cell", i)
            size = img.shape[0]
            pts = read_cell_csv(self.root / f"annotations/{self.split}/cell/{i}.csv")
            img, pts = TR.geom_array(img, g), TR.geom_points(pts, size, g)
            x0, y0, c = TR.random_crop_box(rng, size, self.crop)
            img = img[y0:y0 + c, x0:x0 + c]
            pts = TR.crop_points(pts, x0, y0, c)
            out["cell_img"] = self._finish_img(img, "cell", rng)
            out["cell_mask"] = torch.from_numpy(L.points_to_disk_mask(pts, c, c, self.radius)).long()
            out["cell_points"] = torch.from_numpy(pts)

        if self.task in ("tissue", "pair"):
            img = self._img("tissue", i)
            mask = L.tissue_raw_to_internal(np.array(Image.open(self.root / f"annotations/{self.split}/tissue/{i}.png")))
            img, mask = TR.geom_array(img, g), TR.geom_array(mask, g)
            x0, y0, c = TR.random_crop_box(rng, img.shape[0], self.crop)
            img, mask = img[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c]
            out["tissue_img"] = self._finish_img(img, "tissue", rng)
            out["tissue_mask"] = torch.from_numpy(np.ascontiguousarray(mask)).long()

        if self.task == "pair":
            out["offset"] = torch.from_numpy(TR.geom_offset((m["patch_x_offset"], m["patch_y_offset"]), g))
        return out


def collate(batch):
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        out[k] = vals if k in ("cell_points", "meta") else torch.stack(vals)
    return out
