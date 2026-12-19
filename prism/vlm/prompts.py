"""Prompt construction for the reasoning VLM (image + evidence card + question)."""
import json

SYSTEM = (
    "You are a semiconductor yield engineer reading wafer bin maps. Each small square is one die. "
    "{palette} North is the top of the image. An EVIDENCE CARD computed by measurement tools and a "
    "perception network is provided; it is usually right, but check it against the image. "
    "Answer with the requested format only, without explanation."
)
PALETTE = {
    "wm38": "Black = off-wafer, light grey = pass, red = fail. About 10% of dies fail at random (background noise).",
    "wm811": "Black = off-wafer, grey = pass, white = fail.",
}
FORMAT = {
    ("wm38", "q1"): "Answer Yes or No.",
    ("wm38", "q2"): "Answer with a comma-separated list of defect types (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch), or None.",
    ("wm38", "q3"): "Answer with a comma-separated list of locations in the dataset's vocabulary, or None.",
    ("wm38", "q4"): "Answer in the fixed measured-facts format.",
    ("wm38", "q5"): "Answer with one capital letter.",
}


def build_prompt(dataset, qid, question, options=None, card=None):
    parts = []
    if card is not None:
        parts.append("EVIDENCE CARD:\n" + json.dumps(card, separators=(",", ":")))
    parts.append("QUESTION: " + question.strip())
    if options:
        parts.append("\n".join(f"({k}) {v}" for k, v in sorted(options.items())))
    parts.append(FORMAT.get((dataset, qid), "Answer with one capital letter."))
    return "\n\n".join(parts)


def system_prompt(dataset):
    return SYSTEM.format(palette=PALETTE[dataset])
