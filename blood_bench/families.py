"""Stable source-family labels and the reviewed v2 parent-program quarantine."""

import hashlib
from pathlib import Path


_ALIASES = {
    "byte-matches": "kmp",
    "seat-counts": "fenwick",
    "collision-groups": "dsu",
    "build-waves": "kahn",
    "stride-views": "stride-step",
    "port-bytes": "port-range",
    "thermostat": "temp-band",
    "recent-samples": "bounded-window",
}


def source_family_id(source_file: str) -> str:
    """Label all chunks, edits and repair pairs by their original source file."""
    stem = Path(source_file).stem.lower().replace("_", "-")
    return _ALIASES.get(stem, stem)


# Hash the stripped source as well as checking its family. Copying a file to a
# second input directory under a new name must not bypass the quarantine.
QUARANTINED_PARENTS = {
    # Detached documentation / incomplete vendor workspaces (27 v2 rows).
    "bytes": "7d66dfd531317fc1b4935d41b79a771165f63509ec8cdd988a43b9268f6fcc8f",
    "idioms": "6c226b6ea57a8762f35c88ee69a1dac1d132b0036c700d7eeb94343c85c027b9",
    "ints": "c4a4a321b482f34acb7bae6340f56d8765069d99efca584b463c3ffa2765106d",
    "kqueue-server": "1a32a2dc04af0f418713e7e570526f9907bc3f4b1f8caa34b6e9d915bc1c951a",
    "smoke": "69bd406245e48a98b7ee48988d11e18291667cb271475040c00dcfb780055b2a",
    # Held-out algorithms (12 v2 rows).
    "kahn": "d7e4053ed1a67a87fe56737f721485441a0951e78b2ab2469c3b5d27d262f67c",
    "kmp": "a67678713532f7f0eee2d9dade210a6ad9f61a17e7531500f9f0dae658404d0e",
    "dsu": "317699e2b2a39c42bf851d42b34b9bd9ca63bb4bd452b6560f8b305b21a1161d",
    "fenwick": "ff74531a86b457d200a04b66f2375e842893ae55b95ee90b0b8953b10d0d8ead",
    # Near-transfer parents of the observed confirmation suite.
    "stride-step": "717fba436ca0910f25bb1203ebcae08d3f8125a4b4c2a3c70cf62af884674ce2",
    "port-range": "8702c671cea39a5edd91230c3aa06ff55ba1f841dc61634cf3065828accd8fb0",
    "temp-band": "3f0c5638e6a343b2822e755d0e017498ed22933206146826dcb69ba178bcc283",
    "bounded-window": "87562732980bf1b0244e911f8c88f66a2a1f7d9d458039bc96d7d545901565f7",
}


def quarantined_parent(source_file: str, text: str) -> bool:
    return (
        source_family_id(source_file) in QUARANTINED_PARENTS
        or hashlib.sha256(text.strip().encode()).hexdigest() in QUARANTINED_PARENTS.values()
    )


# Repeated templates keep a common group even across harnesses and languages.
_TASK_FAMILIES = {
    "eval-safe-div-nonzero": "guarded-division",
    "eval-shadow-div-guard": "guarded-division",
    "eval-algo-kahn-topo": "kahn",
    "ctrl-rs-topo-deps": "kahn",
    "ctrl-rs-rle-codec": "rle",
    "train-run-length": "rle",
    "train-port-kind": "port-range",
    "confirm-author-port-range": "port-range",
    "confirm-author-stride-step": "stride-step",
    "confirm-guard-slot-cap": "slot-cap",
    "confirm-guard-temp-band": "temp-band",
    "confirm-bounded-window": "bounded-window",
    "train-bounded-queue": "bounded-window",
    "ctrl-rs-ring-buffer": "bounded-window",
    "confirm-check-rate-limit": "rate-limit",
    "confirm-fsm-kiln": "kiln",
    "plan-blood-refinement-propagation": "slot-cap",
    "plan-blood-recoverable-check": "rate-limit",
    "plan-blood-fsm-verify": "kiln",
}


def task_family_id(task_id: str) -> str:
    return _TASK_FAMILIES.get(task_id, task_id.partition("-")[2].removeprefix("algo-") or task_id)
