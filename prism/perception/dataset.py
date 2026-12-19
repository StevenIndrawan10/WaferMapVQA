import random
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import NUM_TYPES, TYPES, WM811_CLASSES
from ..data.decode import decode_cached
from ..data.targets import targets as get_targets
from ..geometry import D4, IDENTITY, apply_grid
from ..synth import type_masks_from_single
from .common import FACT_NAMES, LocVocab, encode_facts, encode_grid, pad_to, resize_nearest, transform_facts


def build_items(samples, dataset: str, use_pseudo_masks=True) -> List[Dict]:
    items = []
    for s in samples:
        g = np.array(decode_cached(s.image, s.dataset))
        t = get_targets(s)
        it = {"uid": s.uid, "grid": g, "split": s.split, "targets": t,
              "q2_raw": s.qa["q2"].answer if "q2" in s.qa and not s.qa["q2"].options else None}
        if dataset == "wm38":
            it["types"] = t.get("types")
            it["multihot"] = t.get("multihot")
            it["q3"] = t.get("q3")
            it["facts"] = encode_facts(t.get("q4_fields"))
        else:
            it["cls"] = t.get("cls")
            it["types"] = t.get("types")
            it["multihot"] = t.get("multihot")
            it["q3"] = None
            it["facts"] = encode_facts(None)
        it["masks"] = (type_masks_from_single(g, it["types"]) if (use_pseudo_masks and it["types"] is not None)
                       else None)
        items.append(it)
    return items


class WaferDataset(Dataset):
    def __init__(self, items, dataset: str, loc_vocab: Optional[LocVocab] = None, train=False, size=None,
                 synth=None, p_synth=0.0, equivariant_aug=True, seed=0):
        self.items = [it for it in items if (it.get("multihot") is not None or it.get("cls") is not None)]
        self.dataset = dataset
        self.vocab = loc_vocab
        self.train = train
        self.size = size
        self.synth = synth
        self.p_synth = p_synth if (synth is not None and synth.ready()) else 0.0
        self.aug = equivariant_aug
        self.rnd = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def _pack(self, grid, multihot, cls, masks, loc, loc_ok, facts, is_synth):
        x, info, (h, w) = encode_grid(grid, self.size)
        on = torch.from_numpy(x[0] < 0.5)[None]
        if masks is not None:
            m = resize_nearest(masks, self.size) if self.size else masks
            m = pad_to(m.astype(np.float32), info, 0)
            has_mask = True
        else:
            m = np.zeros((NUM_TYPES,) + x.shape[1:], dtype=np.float32)
            has_mask = False
        nloc = len(self.vocab) if self.vocab else 1
        return {
            "x": torch.from_numpy(x),
            "on": on,
            "multihot": torch.from_numpy(np.asarray(multihot if multihot is not None else np.zeros(NUM_TYPES), np.float32)),
            "cls": torch.tensor(-1 if cls is None else int(cls)),
            "masks": torch.from_numpy(m),
            "has_mask": torch.tensor(has_mask),
            "loc": torch.from_numpy(loc if loc is not None else np.zeros(nloc, np.float32)),
            "has_loc": torch.tensor(bool(loc is not None and loc_ok)),
            "facts": torch.from_numpy(facts),
            "synth": torch.tensor(is_synth),
        }

    def __getitem__(self, i):
        if self.train and self.p_synth > 0 and self.rnd.random() < self.p_synth:
            if self.dataset == "wm38":
                grid, types, masks = self.synth.sample()
                mh = np.zeros(NUM_TYPES, np.float32)
                for t in types:
                    mh[TYPES.index(t)] = 1
                cls = None
            else:
                grid, cname, masks = self.synth.sample()
                mh = np.zeros(NUM_TYPES, np.float32)
                mh[TYPES.index(cname)] = 1
                cls = WM811_CLASSES.index(cname)
            if self.aug:
                t = self.rnd.choice(D4)
                grid, masks = apply_grid(grid, t), apply_grid(masks, t)
            return self._pack(grid, mh, cls, masks, None, False, np.full(len(FACT_NAMES), -1, np.int64), True)

        it = self.items[i]
        t = self.rnd.choice(D4) if (self.train and self.aug) else IDENTITY
        grid = apply_grid(it["grid"], t)
        masks = apply_grid(it["masks"], t) if it["masks"] is not None else None
        loc, ok = None, False
        if self.vocab is not None and it.get("q3") is not None:
            v, ok = self.vocab.encode(it["q3"])
            if ok:
                loc = self.vocab.transform(v, t)
                ok = loc is not None
        facts = transform_facts(it["facts"], t)
        return self._pack(grid, it.get("multihot"), it.get("cls"), masks, loc, ok, facts, False)


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch])
    return out
