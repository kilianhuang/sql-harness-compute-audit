#!/usr/bin/env python3
"""Zero-API-cost, Unmodified Official-Comparator Rescorer for Harness-Compute-Allocation.

Re-scores ALL distinct `(domain, uid, sql)` triples across ALL 16 prospective JSONL caches
(both `final_sql` and first-repair `rep1_sql`, plus routing `fallback_sql`) using
unmodified official comparison functions under explicit parent process-kill caps:
  - BIRD (`bird`, `bird_train_unseen`): AlibabaResearch/DAMO-ConvAI@dec31ae3 (bare `execute_sql`, 35s parent kill)
  - Spider 1.0 (`spider1_test_unseen`, `spider1_dev_unseen`) & KaggleDBQA (`kaggledbqa_unseen`):
      taoyds/test-suite-sql-eval@14784c3546 (`eval_exec_match`, nominal 60s helper, 65s parent kill)
  - Spider 2.0-Lite (`spider2`, `spider2_unseen`): official `evaluate_single_sql_instance`
      as a single execution with 65s parent kill (no 12s double-exec wrapper, recovering local062 & local035)
  - EHRSQL-2024 MIMIC-IV (`mimic`): official `ehrsql-2024/scoring_program/scoring_utils.py`
      via project adapter (35s parent kill, no separate inner 30s timeout)

Writes:
  - `results/c1_official_sql_score_map.json`
  - `results/c1_full_official_rescore_audit.json`
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OFFICIAL_DIR = Path(os.environ.get("C1_OFFICIAL_EVAL_DIR", str(ROOT.parent / "official_evaluators")))
OLD_DIR = Path(os.environ.get("C1_HS_DML_DIR", str(ROOT / "external_dbs" / "bird")))
E24_ROOT = Path(os.environ.get("C1_EHRSQL_DIR", str(ROOT / "external_dbs" / "ehrsql-2024")))

sys.path.insert(0, str(OFFICIAL_DIR))
sys.path.insert(0, str(OFFICIAL_DIR / "spider_pkg"))
sys.path.insert(0, str(OLD_DIR))
sys.path.insert(0, str(E24_ROOT / "scoring_program"))

import bird_official_evaluation as bird_off  # noqa: E402
import exec_eval as spider_off  # noqa: E402
import scoring_utils as e24_score  # noqa: E402
import spider2_hs_dml_experiment as sp_mod  # noqa: E402
from run_wave3_preregistered_complexity_and_consensus import get_bird_db_bundle  # noqa: E402
from run_strong_accept_locked_verification import build_mimic_iv_bundle, score_mimic_iv_pred  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


# Preload task metadata maps (100% read-only)
_EVAL_STD = sp_mod.official_spider2_eval.load_jsonl_to_dict(str(sp_mod.GOLD_DIR / "spider2lite_eval.jsonl"))
_META_DICT = sp_mod.official_spider2_eval.load_jsonl_to_dict(str(sp_mod.SPIDER2_DIR / "spider2-lite.jsonl"))
_BIRD_DEV_ALL = {
    f"bird_{r['question_id']}": r
    for r in json.loads((OLD_DIR / "bird_dev_data/dev_20240627/dev.json").read_text(encoding="utf-8"))
}

_EXP4_MAP = {t["uid"]: t for t in json.loads((DATA_DIR / "exp4_heldout_manifest.json").read_text(encoding="utf-8"))["tasks"]}
_EXP5_MAP = {t["uid"]: t for t in json.loads((DATA_DIR / "exp5_natural_manifest.json").read_text(encoding="utf-8"))["tasks"]}

_MIMIC_ANS: dict[str, str] = {}
for _sp in ("train", "valid", "test"):
    _ap = E24_ROOT / "data/mimic_iv" / _sp / "answer.json"
    if _ap.exists():
        for _k, _v in json.loads(_ap.read_text(encoding="utf-8")).items():
            _MIMIC_ANS[_k] = "null" if str(_v).strip().lower() == "null" else e24_score.process_answer(_v)
_MIMIC_DB = str(build_mimic_iv_bundle()["db_path"])


def _score_one_child(q_out: mp.Queue, dom: str, uid: str, sql: str) -> None:
    t0 = time.monotonic()
    s = (sql or "").strip()
    if not s:
        q_out.put((0, "empty_sql", 0.0))
        return
    try:
        if dom == "bird":
            r = _BIRD_DEV_ALL[uid]
            dbp = str(get_bird_db_bundle(r["db_id"])["db_path"])
            res = int(bird_off.execute_sql(s, r["SQL"], dbp))
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom == "bird_train_unseen":
            t = _EXP5_MAP[uid]
            res = int(bird_off.execute_sql(s, t["gold_sql"], t["db_path"]))
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom in ("spider1_test_unseen", "spider1_dev_unseen", "kaggledbqa_unseen"):
            t = _EXP4_MAP[uid] if dom == "spider1_test_unseen" else _EXP5_MAP[uid]
            res = int(
                spider_off.eval_exec_match(
                    db=t["db_path"],
                    p_str=s,
                    g_str=t["gold_sql"],
                    plug_value=False,
                    keep_distinct=True,
                    progress_bar_for_each_datapoint=False,
                )
            )
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom in ("spider2", "spider2_unseen"):
            inst_id = _EXP4_MAP[uid]["orig_id"] if dom == "spider2_unseen" else uid
            with tempfile.TemporaryDirectory() as td:
                pdir = Path(td) / "pred"
                pdir.mkdir()
                (pdir / f"{inst_id}.sql").write_text(s, encoding="utf-8")
                ev = sp_mod.official_spider2_eval.evaluate_single_sql_instance(
                    instance_id=inst_id,
                    eval_standard_dict=_EVAL_STD,
                    spider2sql_metadata=_META_DICT,
                    pred_result_dir=str(pdir),
                    gold_result_dir=str(sp_mod.GOLD_DIR / "exec_result"),
                    temp_dir=td,
                    result_csv_dir=None,
                    timeout=60,
                    sqlite_base_dir=sp_mod.SQLITE_DB_DIR,
                )
                sc = int(float(ev.get("score", 0)) > 0.5)
                err = str(ev.get("error") or "ok")[:80]
                q_out.put((sc, "ok" if sc == 1 else f"sp2:{err}", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom == "mimic":
            raw_id = uid.replace("mimic3_", "").replace("mimic_", "")
            ok, _ = score_mimic_iv_pred(s, _MIMIC_ANS[raw_id], Path(_MIMIC_DB))
            q_out.put((int(ok), "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        else:
            q_out.put((0, f"unknown_dom:{dom}", round((time.monotonic() - t0) * 1000.0, 2)))
    except Exception as exc:
        q_out.put((0, f"err:{type(exc).__name__}:{str(exc)[:60]}", round((time.monotonic() - t0) * 1000.0, 2)))


def main() -> None:
    t_start = time.monotonic()
    # Collect ALL unique (dom, uid, sql) across all 16 JSONL caches (both final_sql AND rep1_sql!)
    unique_items: set[tuple[str, str, str]] = set()
    file_rows: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(CACHE_DIR.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        file_rows[p.name] = rows
        for r in rows:
            dom = str(r.get("domain") or "")
            uid = str(r.get("uid") or "")
            for col in ("final_sql", "rep1_sql", "fallback_sql", "raw_final_sql", "k0_sql"):
                s = (r.get(col) or "").strip()
                if dom and uid and s:
                    unique_items.add((dom, uid, s))

    items = sorted(unique_items)
    print(f"[RESCORE] Total unique (dom, uid, sql) to evaluate with unmodified official evaluators: {len(items)}", flush=True)

    # Fork-safe bounded-concurrency worker loop (hard SIGKILL at 65s for spider2/spider1, 35s for bird/mimic)
    ctx = mp.get_context("fork")
    workers = 14
    score_map: dict[str, dict[str, Any]] = {}
    idx = 0
    active: list[tuple[tuple[str, str, str], Any, Any, float, float]] = []
    done = 0

    def _key(dom: str, uid: str, sql: str) -> str:
        return f"{dom}||{uid}||{hashlib.sha256(sql.encode('utf-8')).hexdigest()[:20]}"

    while idx < len(items) or active:
        while idx < len(items) and len(active) < workers:
            dom, uid, sql = items[idx]
            idx += 1
            lim = 65.0 if dom in ("spider2", "spider2_unseen", "spider1_test_unseen", "spider1_dev_unseen", "kaggledbqa_unseen") else 35.0
            q = ctx.Queue()
            proc = ctx.Process(target=_score_one_child, args=(q, dom, uid, sql))
            proc.start()
            active.append(((dom, uid, sql), proc, q, time.monotonic(), lim))
        still = []
        now = time.monotonic()
        for it, proc, q, ts, lim in active:
            if not proc.is_alive():
                proc.join(0.1)
                try:
                    sc, st, ms = q.get_nowait()
                except Exception:
                    sc, st, ms = 0, "queue_empty", round((now - ts) * 1000.0, 2)
                score_map[_key(*it)] = {"score": int(sc), "status": st, "ms": ms}
                done += 1
            elif now - ts > lim:
                proc.kill()
                proc.join(0.5)
                score_map[_key(*it)] = {"score": 0, "status": f"hard_timeout_{int(lim)}s", "ms": round((now - ts) * 1000.0, 2)}
                done += 1
            else:
                still.append((it, proc, q, ts, lim))
        active = still
        if done and (done % 1000 == 0 or done == len(items)):
            print(f"  progress: {done}/{len(items)} ({time.monotonic() - t_start:.1f}s)", flush=True)
        if active:
            time.sleep(0.015)

    # Save exact score map
    (RESULTS_DIR / "c1_official_sql_score_map.json").write_text(json.dumps(score_map), encoding="utf-8")

    # Audit every file & domain (comparing cached score vs official score on final_sql AND checking rep1_sql!)
    summary: dict[str, Any] = {}
    codex_counterexamples: list[dict[str, Any]] = []
    tot_diffs = 0
    for fname, rows in file_rows.items():
        by_dom: dict[str, dict[str, int]] = {}
        for r in rows:
            dom = str(r.get("domain") or "")
            uid = str(r.get("uid") or "")
            old_sc = int(r.get("score", 0))
            fsql = (r.get("final_sql") or "").strip()
            off_rec = score_map.get(_key(dom, uid, fsql), {"score": 0, "status": "empty_sql", "ms": 0.0}) if fsql else {"score": 0, "status": "empty_sql", "ms": 0.0}
            off_sc = int(off_rec["score"])
            st = by_dom.setdefault(dom, {"n": 0, "old_1": 0, "off_1": 0, "diffs": 0, "old1_off0": 0, "old0_off1": 0, "timeouts": 0})
            st["n"] += 1
            st["old_1"] += old_sc
            st["off_1"] += off_sc
            if old_sc != off_sc:
                st["diffs"] += 1
                tot_diffs += 1
                if old_sc == 1 and off_sc == 0:
                    st["old1_off0"] += 1
                else:
                    st["old0_off1"] += 1
            if "timeout" in off_rec["status"]:
                st["timeouts"] += 1
            if uid in ("local062", "local035") and fname == "exp1c_gate_probe_v2.jsonl":
                codex_counterexamples.append({
                    "file": fname, "model": r.get("model"), "uid": uid,
                    "old_score": old_sc, "official_score": off_sc,
                    "status": off_rec["status"], "ms": off_rec["ms"],
                })
        summary[fname] = by_dom

    audit = {
        "evaluators": {
            "bird": f"AlibabaResearch/DAMO-ConvAI@dec31ae3 (sha256:{_sha256_file(OFFICIAL_DIR / 'bird_official_evaluation.py')}; bare execute_sql, 35s parent kill)",
            "spider_and_kaggledbqa": f"taoyds/test-suite-sql-eval@14784c3546 (sha256:{_sha256_file(OFFICIAL_DIR / 'spider_pkg/exec_eval.py')}; nominal 60s helper, 65s parent kill)",
            "spider2_lite": "official evaluate_single_sql_instance (single-exec, 65s parent kill, zero 12s pre-exec cut)",
            "ehrsql_mimic": "ehrsql-2024/scoring_program/scoring_utils.py via project adapter (35s parent kill, no inner 30s timeout)",
        },
        "n_unique_sqls_scored": len(items),
        "wall_sec": round(time.monotonic() - t_start, 2),
        "total_final_sql_diffs": tot_diffs,
        "codex_spider2_12s_counterexamples": codex_counterexamples,
        "by_file_and_domain": summary,
    }
    (RESULTS_DIR / "c1_full_official_rescore_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[DONE] Rescored {len(items)} unique SQLs in {audit['wall_sec']}s! total_diffs={tot_diffs}", flush=True)
    print("Codex local062/local035 check:", json.dumps(codex_counterexamples, indent=2), flush=True)


if __name__ == "__main__":
    main()
