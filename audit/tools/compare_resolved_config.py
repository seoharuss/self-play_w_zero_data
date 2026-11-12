#!/usr/bin/env python
"""Compare the resolved Hydra config of two trainer stages. verl prints it as a dict at the
top of a stage's log (<iteration dir>/logs/<stage>.log); this prints every key whose value
differs. Two baselines that train alike differ only in paths, names and their own keys.

    python compare_resolved_config.py <stage log A> <stage log B>
"""

import ast
import re
import sys

_TASKRUNNER = re.compile(r"^(?:\x1b\[\d+m)?\(TaskRunner pid=\d+\)(?:\x1b\[0m)? ?(.*)$")


def resolved_config(log_path: str) -> dict:
    """The first dict the TaskRunner prints, flattened to dotted keys."""
    lines, depth = [], 0
    for raw in open(log_path, errors="replace"):
        m = _TASKRUNNER.match(raw.rstrip("\n"))
        if not m or (not lines and not m.group(1).startswith("{'")):
            continue
        lines.append(re.sub(r"\x1b\[\d+m.*$", "", m.group(1)))  # ray's "[repeated ...]" suffix
        depth += lines[-1].count("{") - lines[-1].count("}")
        if depth <= 0:
            break

    def flat(d: dict, prefix: str = "") -> dict:
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
        return out

    return flat(ast.literal_eval("\n".join(lines)))


if __name__ == "__main__":
    a, b = resolved_config(sys.argv[1]), resolved_config(sys.argv[2])
    differing = [k for k in sorted(set(a) | set(b)) if a.get(k, "<missing>") != b.get(k, "<missing>")]
    print(f"{len(a)} and {len(b)} keys, {len(differing)} differ")
    for k in differing:
        print(f"{k}\n    A: {a.get(k, '<missing>')}\n    B: {b.get(k, '<missing>')}")
