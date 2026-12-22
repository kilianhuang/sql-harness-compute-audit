#!/usr/bin/env python3
"""Read-only DBMS diagnostic audit for Harness-Compute-Allocation ($0 API).

Computes three strictly diagnostic, reproducible artifacts from the frozen caches and
score map (no new LLM calls, no modification of confirmatory hypothesis tests):
  1. SQLite compile/prepare check (`EXPLAIN QUERY PLAN`, read-only mode) across all
     1,800 Exp 5 clean drafts and Kimi's `exp4_sp2_local099` slow valid draft,
     separating prepare-stage syntax/schema/driver rejections from runtime execution.
  2. Exp 5 `ERR_SQL` error-class taxonomy (39 crash episodes).
  3. Official comparator wall-time tail across all 4,476 officially passing SQL
     triples in `results/c1_official_sql_score_map.json`, explicitly noting that
     comparator wall time wraps full benchmark evaluation (e.g., dual gold+pred
     execution in BIRD and file/scoring overhead in Spider 2.0) and reporting
     task-level concentration.

External SQLite database roots are supplied via environment variables:
  - C1_DATA_ROOT: root directory containing `data/exp5_unseen_dbs/...` and
    `data/spider1_heldout/...`
  - C1_SPIDER2_ROOT: root directory containing `Spider2/spider2-lite/...`

Writes: `results/c1_dbms_diagnostics.json`.
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import sqlite3
import statistics
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _resolve_db(rel_path: str) -> Path:
    data_root = os.environ.get("C1_DATA_ROOT", str(ROOT))
    sp2_root = os.environ.get("C1_SPIDER2_ROOT", str(ROOT))
    candidates = [
        Path(data_root) / rel_path,
        Path(sp2_root) / rel_path.replace("datasets/", "", 1),
        Path(sp2_root) / rel_path,
        ROOT / rel_path,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Cannot resolve SQLite DB {rel_path!r}. Set C1_DATA_ROOT / C1_SPIDER2_ROOT."
    )


def _classify_k0_error(err: str) -> str:
    e = (err or "").strip()
    if "no such column" in e:
        return "no_such_column"
    if "no such table" in e:
        return "no_such_table"
    if "no such function" in e:
        return "no_such_function"
    if "one statement at a time" in e:
        return "multi_statement_driver"
    if "unrecognized token" in e:
        return "unrecognized_token"
    if "ORDER BY clause should come" in e:
        return "order_by_clause_error"
    if "syntax error" in e:
        return "syntax_error"
    return "other"


def main() -> None:
    score_map = json.loads((RESULTS_DIR / "c1_official_sql_score_map.json").read_text(encoding="utf-8"))
    exp5_manifest = {
        t["uid"]: t
        for t in json.loads((DATA_DIR / "exp5_natural_manifest.json").read_text(encoding="utf-8"))["tasks"]
    }
    exp4_manifest = {
        t["uid"]: t
        for t in json.loads((DATA_DIR / "exp4_heldout_manifest.json").read_text(encoding="utf-8"))["tasks"]
    }

    # 1. Official comparator wall-time tail (all passing score=1 triples)
    passing = []
    for k, v in score_map.items():
        if int(v["score"]) == 1:
            dom, uid, _ = k.split("||", 2)
            passing.append((float(v["ms"]), dom, uid, k))
    n_pass = len(passing)
    tail_summary: dict[str, Any] = {
        "note": (
            "Wall time measures the full official comparison wrapper (including gold+pred "
            "execution in BIRD and file/scoring overhead in Spider 2.0), NOT standalone "
            "predicted-SQL execution latency or a deployment false-trigger rate."
        ),
        "n_passing_triples": n_pass,
        "max_ms": round(max(x[0] for x in passing), 2),
        "thresholds": {},
    }
    for thr_s in (1, 5, 6, 12):
        sub = [x for x in passing if x[0] >= thr_s * 1000.0]
        by_task = collections.Counter((x[1], x[2]) for x in sub)
        tail_summary["thresholds"][f"ge_{thr_s}s"] = {
            "n_triples": len(sub),
            "pct_of_passing": round(100.0 * len(sub) / n_pass, 2),
            "n_distinct_tasks": len(by_task),
            "top_tasks": [[f"{d}:{u}", c] for (d, u), c in by_task.most_common(5)],
        }

    # 2. Read-only SQLite EXPLAIN QUERY PLAN audit on all 1,800 Exp 5 clean drafts
    exp5_rows = [
        json.loads(line)
        for line in (CACHE_DIR / "exp5_k0_drafts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    conns: dict[str, sqlite3.Connection] = {}
    err_taxonomy = collections.Counter()
    err_plan_outcomes = collections.Counter()
    non_err_plan_outcomes = collections.Counter()
    plan_lat_ms: list[float] = []
    err_db_counts = collections.Counter()

    try:
        for row in exp5_rows:
            uid = row["uid"]
            rel_db = exp5_manifest[uid]["db_path"]
            if rel_db not in conns:
                db_file = _resolve_db(rel_db)
                conns[rel_db] = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
            conn = conns[rel_db]
            sql = (row.get("final_sql") or "").strip()
            is_err = row.get("trigger_type") == "ERR_SQL"
            if is_err:
                err_taxonomy[_classify_k0_error(row.get("k0_error") or "")] += 1
                err_db_counts[row["db"]] += 1

            t0 = time.perf_counter()
            try:
                conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
                outcome = "plan_ok"
            except sqlite3.OperationalError:
                outcome = "operational_error"
            except (sqlite3.ProgrammingError, sqlite3.Warning):
                outcome = "driver_multistatement_or_warning"
            except Exception as exc:  # pragma: no cover
                outcome = f"other:{type(exc).__name__}"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            plan_lat_ms.append(dt_ms)

            if is_err:
                err_plan_outcomes[outcome] += 1
            else:
                non_err_plan_outcomes[outcome] += 1

        # 3. Concrete counterexample: Kimi exp4_sp2_local099
        local099_k0 = next(
            json.loads(line)
            for line in (CACHE_DIR / "exp4_k0_drafts.jsonl").read_text(encoding="utf-8").splitlines()
            if '"exp4_sp2_local099"' in line and '"Kimi-K3.1-Pro"' in line
        )
        local099_gp = next(
            json.loads(line)
            for line in (CACHE_DIR / "exp4_gate_probe.jsonl").read_text(encoding="utf-8").splitlines()
            if '"exp4_sp2_local099"' in line and '"Kimi-K3.1-Pro"' in line
        )
        db99 = _resolve_db(exp4_manifest["exp4_sp2_local099"]["db_path"])
        conn99 = sqlite3.connect(f"file:{db99}?mode=ro", uri=True)
        try:
            t0 = time.perf_counter()
            plan99 = conn99.execute(f"EXPLAIN QUERY PLAN {local099_k0['final_sql']}").fetchall()
            plan99_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        finally:
            conn99.close()
    finally:
        for c in conns.values():
            c.close()

    import hashlib

    def _skey(dom: str, uid: str, sql: str) -> str:
        s = (sql or "").strip()
        return f"{dom}||{uid}||{hashlib.sha256(s.encode('utf-8')).hexdigest()[:20]}"

    k0_rec = score_map[_skey("spider2_unseen", "exp4_sp2_local099", local099_k0["final_sql"])]
    rep1_rec = score_map[_skey("spider2_unseen", "exp4_sp2_local099", local099_gp["rep1_sql"])]

    sorted_lat = sorted(plan_lat_ms)
    out = {
        "sqlite_version": sqlite3.sqlite_version,
        "exp5_explain_audit": {
            "n_total_drafts": len(exp5_rows),
            "n_err_sql": sum(err_plan_outcomes.values()),
            "err_sql_plan_outcomes": dict(err_plan_outcomes),
            "n_non_err": sum(non_err_plan_outcomes.values()),
            "non_err_plan_outcomes": dict(non_err_plan_outcomes),
            "plan_latency_ms_excluding_connect": {
                "median": round(statistics.median(sorted_lat), 4),
                "p95": round(sorted_lat[int(0.95 * (len(sorted_lat) - 1))], 4),
                "max": round(max(sorted_lat), 4),
                "n_gt_1ms": sum(1 for x in sorted_lat if x > 1.0),
            },
            "err_taxonomy": dict(err_taxonomy.most_common()),
            "err_distinct_dbs": len(err_db_counts),
        },
        "local099_counterexample": {
            "uid": "exp4_sp2_local099",
            "db": exp4_manifest["exp4_sp2_local099"]["db"],
            "model": "Kimi-K3.1-Pro",
            "k0_explain_plan_ok": True,
            "k0_explain_plan_rows": len(plan99),
            "k0_explain_ms_excluding_connect": plan99_ms,
            "k0_official_score": int(k0_rec["score"]),
            "k0_official_comparator_ms": float(k0_rec["ms"]),
            "local_gate_check_ms": float(local099_gp["gate_check_ms"]),
            "local_gate_trigger_reason": local099_gp["trigger_reason"],
            "rep1_official_score": int(rep1_rec["score"]),
        },
        "official_comparator_walltime_tail": tail_summary,
    }
    out_path = RESULTS_DIR / "c1_dbms_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
