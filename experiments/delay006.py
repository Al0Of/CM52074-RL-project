"""Offline boundary rules. Rows are in chronological order within each run."""
import numpy as np


def links(rows, terminal):
    """False means use one step. Never infer adjacency from matching states."""
    assert len(rows) == len(terminal)
    return np.array([
        not terminal[i] and not a["data_end"]
        and a["episode"] == b["episode"] and a["split"] == b["split"]
        and a["run"] == b["run"] and a["step"] + 1 == b["step"]
        and a["date"] < b["date"]
        for i, (a, b) in enumerate(zip(rows, rows[1:]))
    ] + [False])


def backup(r, done, r_next, done_next, pair, tail, gamma):
    """Tail evaluated at the chosen horizon. Truncations keep their tail."""
    return r + gamma*(1-done)*(pair*r_next + (1-pair + pair*gamma*(1-done_next))*tail)
