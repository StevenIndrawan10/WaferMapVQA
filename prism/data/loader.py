"""Schema-tolerant loader for WM38-VQA v4 / WM811K-VQA v4.

The exact release format is not fixed in the spec, so this module discovers annotation files
(json / jsonl / csv / parquet), guesses field names, groups question rows by image and infers
question ids (Q1..Q5) from the question text when no id is given. Run
`python scripts/inspect_data.py --root <dir>` first: it prints what was detected. If something is
wrong, override names in the config under `data.field_map`.
"""
import csv
import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

LETTERS = "ABCDEFGH"

DEFAULT_FIELD_MAP = {
    "image": ["image", "image_path", "img", "img_path", "file_name", "filename", "path", "image_file",
              "image_name", "wafer_image", "map", "map_path"],
    "question": ["question", "prompt", "query", "q", "text", "instruction"],
    "answer": ["answer", "label", "gt", "ground_truth", "solution", "target", "gt_answer", "answers"],
    "options": ["options", "choices", "candidates", "option", "choice_list"],
    "qid": ["question_type", "qtype", "q_type", "question_id", "qid", "task", "type", "category", "q_index"],
    "uid": ["id", "uid", "sample_id", "wafer_id", "image_id", "map_id", "idx"],
    "split": ["split", "subset", "set", "partition"],
    "nested": ["qa", "qas", "questions", "qa_pairs", "conversations", "messages", "vqa"],
}

_QID_KEYWORDS = [
    ("q1", [r"any defect", r"defective pattern", r"is there any", r"defect.*\?.*yes", r"is the wafer (?:defective|normal)",
            r"any.*defect"]),
    ("q5", [r"root.?cause", r"likely cause", r"\bcause\b", r"why"]),
    ("q4", [r"appearance", r"measured", r"describ", r"description", r"facts", r"what does .* look"]),
    ("q3", [r"where", r"locat", r"position", r"region"]),
    ("q2", [r"type", r"which .*defect", r"what .*pattern", r"categor", r"class"]),
]


@dataclass
class QA:
    qid: str
    question: str
    options: Dict[str, str] = field(default_factory=dict)
    answer: Optional[str] = None
    raw: dict = field(default_factory=dict)

    @property
    def is_mc(self):
        return len(self.options) >= 2


@dataclass
class Sample:
    uid: str
    dataset: str
    split: str
    image: str
    qa: Dict[str, QA] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------

def _read_file(path) -> List[dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for k in ("data", "annotations", "samples", "questions", "items", "records", "train", "test", "val"):
                if isinstance(obj.get(k), list):
                    return obj[k]
            # dict keyed by id
            vals = list(obj.values())
            if vals and all(isinstance(v, dict) for v in vals):
                return [dict(v, **{"id": k}) if "id" not in v else v for k, v in obj.items()]
            if vals and all(isinstance(v, list) for v in vals):  # {image: [qa, ...]}
                return [{"image": k, "qa": v} for k, v in obj.items()]
        return []
    if ext == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if ext == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    return []


def _pick(row: dict, names, fmap):
    for n in fmap.get(names, []):
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def infer_qid(question: str, explicit=None) -> Optional[str]:
    if explicit is not None:
        s = str(explicit).strip().lower()
        m = re.search(r"q?\s*([1-5])\b", s)
        if m:
            return f"q{m.group(1)}"
        for key, qid in (("cause", "q5"), ("appear", "q4"), ("fact", "q4"), ("descr", "q4"), ("loc", "q3"),
                         ("type", "q2"), ("class", "q2"), ("exist", "q1"), ("defect", "q1"), ("binary", "q1")):
            if key in s:
                return qid
    q = (question or "").lower()
    for qid, pats in _QID_KEYWORDS:
        if any(re.search(p, q) for p in pats):
            return qid
    return None


_OPT_SPLIT = re.compile(r"(?:^|\n|\s)\(?([A-H])[\)\.:]\s+", re.M)


def parse_options(question: str, options=None):
    """Return (stem, {letter: text}). Options may be a list, dict, string or embedded in the stem."""
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except Exception:
            question = question + "\n" + options
            options = None
    if isinstance(options, dict) and options:
        return question, {str(k).strip("() .").upper()[:1]: str(v).strip() for k, v in options.items()}
    if isinstance(options, (list, tuple)) and options:
        out = {}
        for i, o in enumerate(options):
            o = str(o).strip()
            m = re.match(r"^\(?([A-H])[\)\.:]\s*(.*)$", o, re.S)
            if m:
                out[m.group(1)] = m.group(2).strip()
            else:
                out[LETTERS[i]] = o
        return question, out
    # embedded "(A) ... (B) ..."
    ms = list(_OPT_SPLIT.finditer(question or ""))
    letters = [m.group(1) for m in ms]
    if len(ms) >= 2 and letters[:2] == ["A", "B"]:
        out = {}
        for i, m in enumerate(ms):
            end = ms[i + 1].start() if i + 1 < len(ms) else len(question)
            out[m.group(1)] = question[m.end():end].strip()
        return question[:ms[0].start()].strip(), out
    return question, {}


def normalize_letter(ans) -> Optional[str]:
    if ans is None:
        return None
    s = str(ans).strip()
    m = re.match(r"^\(?([A-H])\)?(?:[\.\):\s]|$)", s)
    return m.group(1) if m else None


def _strip_image_token(s):
    return re.sub(r"<image>\s*", "", str(s)).strip()


def _expand(row: dict, fmap) -> List[dict]:
    """A row may hold one QA or a list of QAs (nested / conversation style)."""
    for key in fmap["nested"]:
        nested = row.get(key)
        if isinstance(nested, str):
            try:
                nested = json.loads(nested)
            except Exception:
                nested = None
        if isinstance(nested, list) and nested:
            base = {k: v for k, v in row.items() if k != key}
            out = []
            if all(isinstance(t, dict) and ("from" in t or "role" in t) for t in nested):
                q = None
                for turn in nested:
                    who = str(turn.get("from", turn.get("role", ""))).lower()
                    val = turn.get("value", turn.get("content", ""))
                    if isinstance(val, list):  # openai-style content parts
                        val = " ".join(p.get("text", "") for p in val if isinstance(p, dict))
                    if who in ("human", "user"):
                        q = _strip_image_token(val)
                    elif q is not None:
                        out.append(dict(base, question=q, answer=str(val).strip()))
                        q = None
                return out
            for t in nested:
                if isinstance(t, dict):
                    out.append(dict(base, **t))
            return out
    return [row]


def _infer_split(path: str, row: dict, fmap):
    s = _pick(row, "split", fmap)
    if s:
        return str(s).lower()
    toks = re.split(r"[\\/_.\-]", path.lower())
    for name, keys in (("test", ("test", "testing", "private", "public")), ("val", ("val", "valid", "validation", "dev")),
                       ("train", ("train", "training"))):
        if any(k in toks for k in keys):
            return name
    return "train"


def _infer_dataset(path: str, hint: str):
    """Dataset from the file path; the hint is only a fallback (it is used as a filter later)."""
    p = path.lower().replace("\\", "/")
    if "811" in p:
        return "wm811"
    if re.search(r"(?<!\d)38(?!\d)", p) or "mixed" in p:
        return "wm38"
    return hint if hint in ("wm38", "wm811") else "wm38"


class ImageIndex:
    def __init__(self, root):
        self.by_name = {}
        for ext in ("png", "jpg", "jpeg", "bmp", "npy", "tif"):
            for p in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True):
                self.by_name.setdefault(os.path.basename(p), p)
                self.by_name.setdefault(os.path.splitext(os.path.basename(p))[0], p)

    def resolve(self, ref, base_dirs):
        ref = str(ref)
        for b in base_dirs:
            p = os.path.normpath(os.path.join(b, ref))
            if os.path.exists(p):
                return p
        if os.path.exists(ref):
            return ref
        name = os.path.basename(ref.replace("\\", "/"))
        return self.by_name.get(name) or self.by_name.get(os.path.splitext(name)[0])


def find_annotation_files(root):
    files = []
    for ext in ("json", "jsonl", "csv", "parquet"):
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    skip = ("config", "tokenizer", "preprocessor", "adapter", "trainer_state", "results", "predictions", "splits")
    return sorted(f for f in files if not any(s in os.path.basename(f).lower() for s in skip))


def load_samples(root: str, dataset: str = "auto", field_map: dict = None, files=None,
                 verbose: bool = True) -> List[Sample]:
    fmap = {k: list(v) for k, v in DEFAULT_FIELD_MAP.items()}
    for k, v in (field_map or {}).items():
        fmap[k] = [v] if isinstance(v, str) else list(v)
    files = files or find_annotation_files(root)
    index = ImageIndex(root)
    samples: Dict[str, Sample] = {}
    n_rows, n_unresolved, n_noqid = 0, 0, 0
    for path in files:
        rows = _read_file(path)
        for row in rows:
            if not isinstance(row, dict):
                continue
            for r in _expand(row, fmap):
                n_rows += 1
                img_ref = _pick(r, "image", fmap)
                if isinstance(img_ref, (list, tuple)):
                    img_ref = img_ref[0] if img_ref else None
                if isinstance(img_ref, dict):
                    img_ref = img_ref.get("path") or img_ref.get("file_name")
                img = index.resolve(img_ref, [os.path.dirname(path), root]) if img_ref else None
                if img is None:
                    n_unresolved += 1
                    continue
                question = _strip_image_token(_pick(r, "question", fmap) or "")
                stem, opts = parse_options(question, _pick(r, "options", fmap))
                qid = infer_qid(stem, _pick(r, "qid", fmap))
                if qid is None:
                    n_noqid += 1
                    continue
                ans = _pick(r, "answer", fmap)
                if isinstance(ans, (list, tuple)):
                    ans = ", ".join(map(str, ans))
                if ans is not None and opts:
                    ans = normalize_letter(ans) or str(ans).strip()
                ds = _infer_dataset(path + " " + img, dataset)
                uid_raw = _pick(r, "uid", fmap)
                uid = f"{ds}:{os.path.splitext(os.path.basename(img))[0]}"
                split = _infer_split(path + "/" + img, r, fmap)
                s = samples.get(uid)
                if s is None:
                    s = samples[uid] = Sample(uid=uid, dataset=ds, split=split, image=img,
                                              meta={"source_id": uid_raw, "annotation_file": path})
                s.qa[qid] = QA(qid=qid, question=stem, options=opts,
                               answer=None if ans is None else str(ans).strip(), raw=r)
    out = list(samples.values())
    if verbose:
        print(f"[loader] {len(files)} annotation files, {n_rows} QA rows -> {len(out)} maps "
              f"(unresolved images: {n_unresolved}, rows without question id: {n_noqid})")
    return out


def load_from_config(cfg, verbose=True) -> List[Sample]:
    d = cfg["data"]
    samples = load_samples(d["root"], d.get("dataset", "auto"), d.get("field_map"), d.get("files"), verbose)
    if d.get("dataset") in ("wm38", "wm811"):
        samples = [s for s in samples if s.dataset == d["dataset"]]
    return samples
