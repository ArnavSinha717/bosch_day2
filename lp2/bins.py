"""Aggregate per-line events into 5-minute bins with DuckDB (spills to E: when memory is short).

    python -m lp2.bins bgl thunderbird

Outputs in data/day2/bins/
    <system>_tpl.parquet     bin, tpl, n                      (how often each template occurred per bin)
    <system>_stats.parquet   bin, n, nodes, err_nodes, top_node_n, alerts
    <system>_alerts.parquet  ts, line_no, node, label, tpl     (every labelled alert line, time order)
"""
from __future__ import annotations

import sys

from . import common as C


def run(system: str) -> dict:
    con = C.duck(5.0)
    ev = f"read_parquet('{C.events_glob(system)}')"
    tp = f"read_parquet('{(C.TEMPLATES / f'{system}.parquet').as_posix()}')"
    out = C.BINS
    con.execute(f"""COPY (SELECT ts // {C.BIN_S} AS bin, tpl, count(*)::INTEGER AS n FROM {ev} GROUP BY 1, 2)
                    TO '{(out / f'{system}_tpl.parquet').as_posix()}' (FORMAT parquet)""")
    C.log(f"{system}: tpl bins written")
    con.execute(f"""COPY (
        WITH e AS (SELECT ts // {C.BIN_S} AS bin, node, label, t.lexsev FROM {ev} JOIN {tp} t USING (tpl)),
        per_node AS (SELECT bin, node, count(*) AS c, max(lexsev) AS ms, count(label) AS a FROM e GROUP BY 1, 2)
        SELECT bin, sum(c)::BIGINT AS n, count(*)::INTEGER AS nodes,
               count(*) FILTER (WHERE ms >= 2)::INTEGER AS err_nodes,
               max(c)::BIGINT AS top_node_n, sum(a)::BIGINT AS alerts,
               count(*) FILTER (WHERE a > 0)::INTEGER AS alert_nodes
        FROM per_node GROUP BY 1 ORDER BY 1)
        TO '{(out / f'{system}_stats.parquet').as_posix()}' (FORMAT parquet)""")
    C.log(f"{system}: stats written")
    con.execute(f"""COPY (SELECT ts, line_no, node, label, tpl FROM {ev} WHERE label IS NOT NULL ORDER BY ts, line_no)
                    TO '{(out / f'{system}_alerts.parquet').as_posix()}' (FORMAT parquet)""")
    s = con.execute(f"""SELECT count(*), min(bin), max(bin), sum(n), sum(alerts)
                        FROM read_parquet('{(out / f'{system}_stats.parquet').as_posix()}')""").fetchone()
    stats = {"system": system, "active_bins": s[0], "first_bin": s[1], "last_bin": s[2], "span_days": (s[2] - s[1]) * C.BIN_S / 86400,
             "lines": s[3], "alert_lines": s[4]}
    C.write_json(C.REPORTS / f"bins_{system}.json", stats)
    C.log(f"bins {stats}")
    return stats


if __name__ == "__main__":
    for s in sys.argv[1:] or C.SYSTEMS:
        run(s)
