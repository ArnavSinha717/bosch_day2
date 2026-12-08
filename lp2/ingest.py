"""Stream a raw BGL / Thunderbird log into per-line parquet parts plus a template table.

    python -m lp2.ingest bgl
    python -m lp2.ingest thunderbird [--max-lines N] [--workers 6]

The main process reads the raw file (Thunderbird straight out of the .tar.gz, never extracted: 32 GB raw)
in ~24 MB blocks cut on newline boundaries and hands each block to a worker. A worker parses its lines,
writes one parquet part (line_no, ts, node, label, tpl) and returns the templates it saw. Line numbers are
1-based positions in the original file, so every row points back to its raw line.

Outputs
    data/day2/events/<system>/part-NNNNNN.parquet
    data/day2/templates/<system>.parquet  (tpl, template, sample, n, first_line, n_alert, lexsev)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import tarfile
import time
from pathlib import Path

from . import common as C
from .textnorm import PARSERS, lexical_severity, tpl_id

BLOCK = 24 * 1024 * 1024
SOURCES = {
    "bgl": ("file", C.RAW / "bgl" / "BGL.log"),
    "thunderbird": ("tar", C.RAW / "Thunderbird.tar.gz"),
}


def _blocks(system: str, max_lines: int | None):
    """Yield (chunk_no, first_line_no, bytes) cut on newline boundaries."""
    kind, path = SOURCES[system]
    if kind == "tar":
        tf = tarfile.open(path, "r|gz")
        member = next(m for m in tf if m.isfile())
        fh = tf.extractfile(member)
    else:
        fh = open(path, "rb")
    rest = b""
    line_no = 1
    chunk = 0
    try:
        while True:
            buf = fh.read(BLOCK)
            if not buf:
                if rest:
                    yield chunk, line_no, rest
                return
            buf = rest + buf
            cut = buf.rfind(b"\n")
            if cut < 0:
                rest = buf
                continue
            body, rest = buf[: cut + 1], buf[cut + 1:]
            n = body.count(b"\n")
            if max_lines is not None and line_no - 1 + n >= max_lines:
                keep = max_lines - (line_no - 1)
                parts = body.split(b"\n", keep)
                yield chunk, line_no, b"\n".join(parts[:keep]) + b"\n"
                return
            yield chunk, line_no, body
            line_no += n
            chunk += 1
    finally:
        fh.close()


def _work(args):
    system, chunk, first_line, data, out_dir = args
    import pyarrow as pa
    import pyarrow.parquet as pq

    parse = PARSERS[system]
    line_no, ts, node, label, tpl = [], [], [], [], []
    seen: dict[str, list] = {}   # template -> [id, sample, n, first_line, n_alert]
    bad = 0
    text = data.decode("utf-8", "replace")
    for i, line in enumerate(text.splitlines()):
        r = parse(line)
        if r is None:
            bad += 1
            continue
        lab, t, nd, template = r
        s = seen.get(template)
        if s is None:
            s = seen[template] = [tpl_id(template), line[:400], 0, first_line + i, 0]
        s[2] += 1
        if lab is not None:
            s[4] += 1
        line_no.append(first_line + i)
        ts.append(t)
        node.append(nd)
        label.append(lab)
        tpl.append(s[0])
    table = pa.table({
        "line_no": pa.array(line_no, pa.int64()),
        "ts": pa.array(ts, pa.int64()),
        "node": pa.array(node, pa.string()).dictionary_encode(),
        "label": pa.array(label, pa.string()).dictionary_encode(),
        "tpl": pa.array(tpl, pa.int64()),
    })
    pq.write_table(table, Path(out_dir) / f"part-{chunk:06d}.parquet", compression="zstd")
    return chunk, len(line_no), bad, {k: v for k, v in seen.items()}


def run(system: str, max_lines: int | None = None, workers: int = 6) -> dict:
    out_dir = C.EVENTS / system
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    templates: dict[str, list] = {}
    rows = bad = 0
    t0 = time.time()
    ctx = mp.get_context("spawn")
    done = 0

    def merge(result):
        nonlocal rows, bad, done
        chunk, n, nb, seen = result
        rows += n
        bad += nb
        done += 1
        for template, (tid, sample, cnt, first, nal) in seen.items():
            cur = templates.get(template)
            if cur is None:
                templates[template] = [tid, sample, cnt, first, nal]
            else:
                cur[2] += cnt
                cur[4] += nal
                if first < cur[3]:
                    cur[3], cur[1] = first, sample
        if done % 20 == 0:
            el = time.time() - t0
            C.log(f"{system}: {rows:,} rows, {len(templates):,} templates, {rows / max(el, 1e-9):,.0f} lines/s")

    # Bounded in-flight work: Pool.imap would read the whole 32 GB stream ahead into memory.
    with ctx.Pool(workers, maxtasksperchild=50) as pool:
        pending = []
        for c, fl, b in _blocks(system, max_lines):
            pending.append(pool.apply_async(_work, ((system, c, fl, b, str(out_dir)),)))
            while len(pending) >= workers * 2:
                merge(pending.pop(0).get())
        for p in pending:
            merge(p.get())
    import pyarrow as pa
    import pyarrow.parquet as pq
    items = sorted(templates.items(), key=lambda kv: -kv[1][2])
    tab = pa.table({
        "tpl": pa.array([v[0] for _, v in items], pa.int64()),
        "template": [k for k, _ in items],
        "sample": [v[1] for _, v in items],
        "n": pa.array([v[2] for _, v in items], pa.int64()),
        "first_line": pa.array([v[3] for _, v in items], pa.int64()),
        "n_alert": pa.array([v[4] for _, v in items], pa.int64()),
        "lexsev": pa.array([lexical_severity(k) for k, _ in items], pa.int8()),
    })
    pq.write_table(tab, C.TEMPLATES / f"{system}.parquet")
    stats = {"system": system, "rows": rows, "unparsed_lines": bad, "templates": len(templates),
             "seconds": round(time.time() - t0, 1), "max_lines": max_lines}
    C.write_json(C.REPORTS / f"ingest_{system}.json", stats)
    C.log(f"done {stats}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=sorted(SOURCES))
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.system, a.max_lines, a.workers)
