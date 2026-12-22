#!/usr/bin/env python3
"""Self-contained, Unmodified Official-Comparator Rescorer for Harness-Compute-Allocation.

Re-scores ALL distinct `(domain, uid, sql)` triples across ALL 16 prospective JSONL caches
(both `final_sql` and first-repair `rep1_sql`, plus routing `fallback_sql`) using ONLY
unmodified upstream official comparison functions under explicit parent process-kill caps
(zero unbundled author helper modules required):
  - BIRD (`bird`, `bird_train_unseen`): AlibabaResearch/DAMO-ConvAI@dec31ae3
      (bare `execute_sql`, 35s parent kill)
  - Spider 1.0 (`spider1_test_unseen`, `spider1_dev_unseen`) & KaggleDBQA (`kaggledbqa_unseen`):
      taoyds/test-suite-sql-eval@14784c3546 (`eval_exec_match`, nominal 60s helper,
      65s parent kill; `--keep-distinct true` primary or `--keep-distinct false` sensitivity)
  - Spider 2.0-Lite (`spider2`, `spider2_unseen`): official `evaluate_single_sql_instance`
      as a single execution with 65s parent kill (no 12s double-exec wrapper)
  - EHRSQL-2024 MIMIC-IV (`mimic`): official `ehrsql-2024/scoring_program/scoring_utils.py`
      + `postprocessing.py` (35s parent kill, no separate inner 30s timeout)

External public benchmark / official evaluator roots (set via environment variables):
  - C1_OFFICIAL_EVAL_DIR : directory containing `bird_official_evaluation.py` and `spider_pkg/exec_eval.py`
  - C1_BIRD_DEV_DIR      : directory containing `dev_20240627/dev.json` and `dev_20240627/dev_databases/`
  - C1_SPIDER2_DIR       : path to `Spider2/spider2-lite`
  - C1_EHRSQL_DIR        : path to `ehrsql-2024`
  - C1_DATA_ROOT         : root directory resolving relative `data/...` paths in Exp 4/5 manifests

Writes:
  - Primary (`--keep-distinct true`):
      `results/c1_official_sql_score_map.json`
      `results/c1_full_official_rescore_audit.json`
  - Sensitivity (`--keep-distinct false`):
      `results/c1_sp1_keep_distinct_false_score_map.json`
      `results/c1_sp1_keep_distinct_false_sensitivity.json` (when `spider1_test_unseen` scored)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import types
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"


def _key(dom: str, uid: str, sql: str) -> str:
    return f"{dom}||{uid}||{hashlib.sha256(sql.encode('utf-8')).hexdigest()[:20]}"


def _resolve_manifest_db(rel_path: str, data_root: Path, sp2_dir: Path) -> str:
    p = Path(rel_path)
    if p.is_absolute() and p.exists():
        return str(p)
    candidates = [
        data_root / rel_path,
        sp2_dir.parent.parent / rel_path.replace("datasets/", "", 1),
        sp2_dir / rel_path,
        ROOT / rel_path,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        f"Cannot resolve SQLite DB {rel_path!r}. Set C1_DATA_ROOT / C1_SPIDER2_DIR."
    )


# Runtime state populated in main() before forking workers
_STATE: dict[str, Any] = {}


def _score_mimic_iv_pred(pred_sql: str, gold_ans_str: str, db_path: str) -> int:
    """Official EHRSQL-2024 exact evaluation (`scoring_utils.py` + `postprocessing.py`)."""
    e24_score = _STATE["e24_score"]
    e24_post = _STATE["e24_post"]
    p_clean = (pred_sql or "").strip()
    if (not p_clean) or p_clean.lower() in ("null", "unanswerable"):
        pred_exec = "null"
    else:
        proc_q = e24_post.post_process_sql(p_clean)
        _, pred_exec = e24_score.execute_sql_wrapper("q", proc_q, db_path, "pred")
    if gold_ans_str == "null":
        return int(pred_exec == "null")
    return int(pred_exec == gold_ans_str)


def _score_one_child(q_out: mp.Queue, dom: str, uid: str, sql: str) -> None:
    t0 = time.monotonic()
    s = (sql or "").strip()
    if not s:
        q_out.put((0, "empty_sql", 0.0))
        return
    try:
        if dom == "bird":
            r = _STATE["bird_dev_all"][uid]
            dbp = str(_STATE["bird_dev_dbs"] / r["db_id"] / f"{r['db_id']}.sqlite")
            res = int(_STATE["bird_off"].execute_sql(s, r["SQL"], dbp))
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom == "bird_train_unseen":
            t = _STATE["exp5_map"][uid]
            dbp = _resolve_manifest_db(t["db_path"], _STATE["data_root"], _STATE["sp2_dir"])
            res = int(_STATE["bird_off"].execute_sql(s, t["gold_sql"], dbp))
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom in ("spider1_test_unseen", "spider1_dev_unseen", "kaggledbqa_unseen"):
            t = _STATE["exp4_map"][uid] if dom == "spider1_test_unseen" else _STATE["exp5_map"][uid]
            dbp = _resolve_manifest_db(t["db_path"], _STATE["data_root"], _STATE["sp2_dir"])
            res = int(
                _STATE["spider_off"].eval_exec_match(
                    db=dbp,
                    p_str=s,
                    g_str=t["gold_sql"],
                    plug_value=False,
                    keep_distinct=bool(_STATE["keep_distinct"]),
                    progress_bar_for_each_datapoint=False,
                )
            )
            q_out.put((res, "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom in ("spider2", "spider2_unseen"):
            inst_id = _STATE["exp4_map"][uid]["orig_id"] if dom == "spider2_unseen" else uid
            with tempfile.TemporaryDirectory() as td:
                pdir = Path(td) / "pred"
                pdir.mkdir()
                (pdir / f"{inst_id}.sql").write_text(s, encoding="utf-8")
                ev = _STATE["sp2_eval"].evaluate_single_sql_instance(
                    instance_id=inst_id,
                    eval_standard_dict=_STATE["sp2_eval_std"],
                    spider2sql_metadata=_STATE["sp2_meta"],
                    pred_result_dir=str(pdir),
                    gold_result_dir=str(_STATE["sp2_gold_dir"] / "exec_result"),
                    temp_dir=td,
                    result_csv_dir=None,
                    timeout=60,
                    sqlite_base_dir=_STATE["sp2_sqlite_dir"],
                )
                sc = int(float(ev.get("score", 0)) > 0.5)
                err = str(ev.get("error") or "ok")[:80]
                q_out.put((sc, "ok" if sc == 1 else f"sp2:{err}", round((time.monotonic() - t0) * 1000.0, 2)))
        elif dom == "mimic":
            raw_id = uid.replace("mimic3_", "").replace("mimic_", "")
            ok = _score_mimic_iv_pred(s, _STATE["mimic_ans"][raw_id], _STATE["mimic_db"])
            q_out.put((int(ok), "ok", round((time.monotonic() - t0) * 1000.0, 2)))
        else:
            q_out.put((0, f"unknown_dom:{dom}", round((time.monotonic() - t0) * 1000.0, 2)))
    except Exception as exc:
        q_out.put((0, f"err:{type(exc).__name__}:{str(exc)[:60]}", round((time.monotonic() - t0) * 1000.0, 2)))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Re-score cached SQL predictions with unmodified official comparison functions."
    )
    ap.add_argument(
        "--keep-distinct",
        choices=("true", "false"),
        default="true",
        help="Spider 1.0 / KaggleDBQA eval_exec_match keep_distinct flag (true=primary, false=CLI-default sensitivity).",
    )
    ap.add_argument(
        "--domains",
        default="",
        help="Optional comma-separated domain subset (default: all domains across all 16 caches).",
    )
    ap.add_argument("--workers", type=int, default=14, help="Fork-isolated worker processes (default: 14).")
    ap.add_argument("--uid-filter", default="", help="Optional comma-separated UID subset for smoke testing (writes no canonical output).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    keep_distinct = args.keep_distinct == "true"
    dom_filter = {d.strip() for d in args.domains.split(",") if d.strip()}
    uid_filter = {u.strip() for u in args.uid_filter.split(",") if u.strip()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    official_dir = Path(os.environ.get("C1_OFFICIAL_EVAL_DIR", str(ROOT.parent / "official_evaluators")))
    bird_dev_dir = Path(os.environ.get("C1_BIRD_DEV_DIR", str(ROOT / "external_dbs/bird_dev_data")))
    sp2_dir = Path(os.environ.get("C1_SPIDER2_DIR", str(ROOT / "external_dbs/Spider2/spider2-lite")))
    e24_root = Path(os.environ.get("C1_EHRSQL_DIR", str(ROOT / "external_dbs/ehrsql-2024")))
    data_root = Path(os.environ.get("C1_DATA_ROOT", str(ROOT)))

    for p in (official_dir, official_dir / "spider_pkg", sp2_dir / "evaluation_suite", e24_root / "scoring_program", e24_root / "utils"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import bird_official_evaluation as bird_off  # type: ignore
    import exec_eval as spider_off  # type: ignore
    import postprocessing as e24_post  # type: ignore
    import scoring_utils as e24_score  # type: ignore
    # Upstream Spider2 evaluate.py imports google.cloud.bigquery even for local SQLite;
    # provide minimal no-op stubs only when the optional cloud SDK is absent.
    for _mod_name in ("google", "google.cloud", "google.cloud.bigquery", "snowflake", "snowflake.connector"):
        if _mod_name not in sys.modules:
            _stub = types.ModuleType(_mod_name)
            sys.modules[_mod_name] = _stub
    if not hasattr(sys.modules["google.cloud"], "bigquery"):
        sys.modules["google.cloud"].bigquery = sys.modules["google.cloud.bigquery"]  # type: ignore[attr-defined]
    if not hasattr(sys.modules["snowflake"], "connector"):
        sys.modules["snowflake"].connector = sys.modules["snowflake.connector"]  # type: ignore[attr-defined]
    import evaluate as sp2_eval  # type: ignore

    sp2_gold_dir = sp2_dir / "evaluation_suite" / "gold"
    mimic_ans: dict[str, str] = {}
    for sp in ("train", "valid", "test"):
        ap_f = e24_root / "data/mimic_iv" / sp / "answer.json"
        if ap_f.exists():
            for k, v in json.loads(ap_f.read_text(encoding="utf-8")).items():
                mimic_ans[k] = "null" if str(v).strip().lower() == "null" else e24_score.process_answer(v)

    _STATE.update(
        {
            "keep_distinct": keep_distinct,
            "data_root": data_root,
            "sp2_dir": sp2_dir,
            "sp2_gold_dir": sp2_gold_dir,
            "sp2_sqlite_dir": sp2_dir / "resource/databases/spider2-localdb",
            "bird_off": bird_off,
            "spider_off": spider_off,
            "e24_score": e24_score,
            "e24_post": e24_post,
            "sp2_eval": sp2_eval,
            "sp2_eval_std": sp2_eval.load_jsonl_to_dict(str(sp2_gold_dir / "spider2lite_eval.jsonl")),
            "sp2_meta": sp2_eval.load_jsonl_to_dict(str(sp2_dir / "spider2-lite.jsonl")),
            "bird_dev_dbs": bird_dev_dir / "dev_20240627/dev_databases",
            "bird_dev_all": {
                f"bird_{r['question_id']}": r
                for r in json.loads((bird_dev_dir / "dev_20240627/dev.json").read_text(encoding="utf-8"))
            },
            "exp4_map": {
                t["uid"]: t
                for t in json.loads((DATA_DIR / "exp4_heldout_manifest.json").read_text(encoding="utf-8"))["tasks"]
            },
            "exp5_map": {
                t["uid"]: t
                for t in json.loads((DATA_DIR / "exp5_natural_manifest.json").read_text(encoding="utf-8"))["tasks"]
            },
            "mimic_ans": mimic_ans,
            "mimic_db": str(e24_root / "data/mimic_iv/mimic_iv.sqlite"),
        }
    )

    t_start = time.monotonic()
    unique_items: set[tuple[str, str, str]] = set()
    file_rows: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(CACHE_DIR.glob("*.jsonl")):
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        file_rows[p.name] = rows
        for r in rows:
            dom = str(r.get("domain") or "")
            uid = str(r.get("uid") or "")
            if dom_filter and dom not in dom_filter:
                continue
            if uid_filter and uid not in uid_filter:
                continue
            for col in ("final_sql", "rep1_sql", "fallback_sql", "raw_final_sql", "k0_sql"):
                s = (r.get(col) or "").strip()
                if dom and uid and s:
                    unique_items.add((dom, uid, s))

    items = sorted(unique_items)
    print(
        f"[RESCORE] unique triples={len(items)}, keep_distinct={keep_distinct}, workers={args.workers}",
        flush=True,
    )

    ctx = mp.get_context("fork")
    score_map: dict[str, dict[str, Any]] = {}
    idx = 0
    active: list[tuple[tuple[str, str, str], Any, Any, float, float]] = []
    done = 0

    while idx < len(items) or active:
        while idx < len(items) and len(active) < args.workers:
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

    if uid_filter:
        n_pos = sum(1 for v in score_map.values() if int(v["score"]) == 1)
        print(f"[SMOKE OK] uid_filter={sorted(uid_filter)} scored={len(score_map)} positive={n_pos}", flush=True)
        for k, v in sorted(score_map.items())[:6]:
            print(f"  {k}: {v}", flush=True)
        return

    if not keep_distinct:
        out_map = RESULTS_DIR / "c1_sp1_keep_distinct_false_score_map.json"
        out_map.write_text(json.dumps(score_map), encoding="utf-8")
        # Also regenerate exp4_spider1_paired_true_gp1_rep1_sql consumed by build_c1_tables_and_figures.py
        fl_rows = {
            (r["model"], r["uid"]): r
            for r in file_rows.get("exp4_free_loop_k2.jsonl", [])
            if r.get("domain") == "spider1_test_unseen" and "Astra" not in str(r.get("model", ""))
        }
        gp_rows = {
            (r["model"], r["uid"]): r
            for r in file_rows.get("exp4_gate_probe.jsonl", [])
            if r.get("domain") == "spider1_test_unseen" and "Astra" not in str(r.get("model", ""))
        }
        shared = sorted(set(fl_rows) & set(gp_rows))
        if shared:
            gp1_off = fl_off = gp1_old = fl_old = wins = losses = 0
            for mk in shared:
                rf, rg = fl_rows[mk], gp_rows[mk]
                s_fl = (rf.get("final_sql") or "").strip()
                s_gp = (rg.get("rep1_sql") or rg.get("final_sql") or "").strip()
                of = int(score_map.get(_key("spider1_test_unseen", mk[1], s_fl), {"score": 0})["score"])
                og = int(score_map.get(_key("spider1_test_unseen", mk[1], s_gp), {"score": 0})["score"])
                fl_off += of
                gp1_off += og
                fl_old += int(rf.get("score", 0))
                gp1_old += int(rg.get("rep1_score", rg.get("score", 0)))
                if og == 1 and of == 0:
                    wins += 1
                elif og == 0 and of == 1:
                    losses += 1
            sens_p = RESULTS_DIR / "c1_sp1_keep_distinct_false_sensitivity.json"
            existing = json.loads(sens_p.read_text(encoding="utf-8")) if sens_p.exists() else {}
            existing["exp4_spider1_paired_true_gp1_rep1_sql"] = {
                "note": "Regenerated directly from rescore_c1_all_official.py --keep-distinct false using rep1_sql (true GP1).",
                "n": len(shared),
                "gp1_old_rep1": gp1_old,
                "fl_old": fl_old,
                "delta_old_pp": round(100.0 * (gp1_old - fl_old) / len(shared), 2),
                "gp1_official_rep1": gp1_off,
                "fl_official": fl_off,
                "delta_official_pp": round(100.0 * (gp1_off - fl_off) / len(shared), 2),
                "official_wins": wins,
                "official_losses": losses,
            }
            sens_p.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
            print(
                f"[DONE] Updated {sens_p.name}: GP1={gp1_off}/{len(shared)} vs FL={fl_off}/{len(shared)} "
                f"({existing['exp4_spider1_paired_true_gp1_rep1_sql']['delta_official_pp']:+.2f} pp, {wins}W/{losses}L)",
                flush=True,
            )
        print(f"[DONE] Saved CLI-default keep_distinct=False score map -> {out_map} ({len(score_map)} entries)", flush=True)
        return

    (RESULTS_DIR / "c1_official_sql_score_map.json").write_text(json.dumps(score_map), encoding="utf-8")

    summary: dict[str, Any] = {}
    codex_counterexamples: list[dict[str, Any]] = []
    tot_diffs = 0
    for fname, rows in file_rows.items():
        by_dom: dict[str, dict[str, int]] = {}
        for r in rows:
            dom = str(r.get("domain") or "")
            uid = str(r.get("uid") or "")
            if dom_filter and dom not in dom_filter:
                continue
            if uid_filter and uid not in uid_filter:
                continue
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
            "bird": f"AlibabaResearch/DAMO-ConvAI@dec31ae3 (sha256:{_sha256_file(official_dir / 'bird_official_evaluation.py')}; bare execute_sql, 35s parent kill)",
            "spider_and_kaggledbqa": f"taoyds/test-suite-sql-eval@14784c3546 (sha256:{_sha256_file(official_dir / 'spider_pkg/exec_eval.py')}; nominal 60s helper, 65s parent kill)",
            "spider2_lite": "official evaluate_single_sql_instance (single-exec, 65s parent kill, zero 12s pre-exec cut)",
            "ehrsql_mimic": "ehrsql-2024/scoring_program/scoring_utils.py + postprocessing.py (35s parent kill, no inner 30s timeout)",
        },
        "n_unique_sqls_scored": len(items),
        "wall_sec": round(time.monotonic() - t_start, 2),
        "total_final_sql_diffs": tot_diffs,
        "codex_spider2_12s_counterexamples": codex_counterexamples,
        "by_file_and_domain": summary,
    }
    (RESULTS_DIR / "c1_full_official_rescore_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[DONE] Rescored {len(items)} unique SQLs in {audit['wall_sec']}s! total_diffs={tot_diffs}", flush=True)


if __name__ == "__main__":
    main()
