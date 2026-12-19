"""Convert the public WM-811K pickle (LSWMD.pkl) into a plain .npz, safely.

The pickle is loaded with a whitelisting unpickler (numpy / pandas classes only), so the file
cannot run arbitrary code. Output: <out>.npz with
  grids  : object array of uint8 die grids (0 off, 1 pass, 2 fail), native size
  label  : str, one of the 9 WM-811K classes ('none' for normal), '' if unlabelled
  lot    : str lot name (used for leak-free grouping)
Only labelled wafers are kept.

python -I scripts/convert_wm811k.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/wm811k
"""
import argparse
import pickle

import numpy as np

_ALLOWED = ("numpy", "pandas", "builtins", "collections", "copyreg", "datetime")
_RENAME = {"__builtin__": "builtins", "copy_reg": "copyreg", "pandas.indexes.base": "pandas.core.indexes.base",
           "pandas.indexes.range": "pandas.core.indexes.range",
           "pandas.indexes.numeric": "pandas.core.indexes.base",
           "pandas.indexes.multi": "pandas.core.indexes.multi",
           "pandas.core.indexes.numeric": "pandas.core.indexes.base"}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module = _RENAME.get(module, module)
        if not module.split(".")[0] in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if module == "builtins" and name in ("eval", "exec", "compile", "open", "__import__", "getattr"):
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if module == "pandas.core.indexes.base" and name in ("Int64Index", "Float64Index", "UInt64Index"):
            import pandas as pd
            return pd.Index
        return super().find_class(module, name)


def _label(v):
    try:
        while isinstance(v, (list, np.ndarray)) and len(v):
            v = v[0]
        v = str(v) if not isinstance(v, (list, np.ndarray)) else ""
        return "" if v == "0" else v       # the MIR-Lab copy (WM811K.pkl) writes '0' for unlabelled wafers
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.pkl, "rb") as f:
        df = SafeUnpickler(f, encoding="latin1").load()
    print("rows", len(df), "columns", list(df.columns))
    grids, labels, lots = [], [], []
    for wm, ft, lot in zip(df["waferMap"].values, df["failureType"].values, df["lotName"].values):
        lab = _label(ft)
        if lab == "":
            continue
        grids.append(np.asarray(wm, dtype=np.uint8))
        labels.append(lab)
        lots.append(str(lot))
    g = np.empty(len(grids), dtype=object)
    g[:] = grids
    np.savez_compressed(a.out + ".npz", grids=g, label=np.array(labels), lot=np.array(lots))
    from collections import Counter
    print("kept", len(grids), Counter(labels))


if __name__ == "__main__":
    main()
