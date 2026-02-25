#!/usr/bin/env python3
"""SSH-stream controller for smoke and SLURM checklist extraction flows.

Reads a single JSON request from stdin in ``slurm_extract`` mode, then emits
line-delimited JSON (NDJSON) events to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


BASE_DIR = Path("/coc/pskynet6/jzheng390/gavel/src/extract_checklist_from_documents/gavel_agent")
PYTHON_BIN = "/coc/pskynet6/jzheng390/miniconda3/envs/gavel-dev/bin/python"
SBATCH_SCRIPT = BASE_DIR / "run_agent.sbatch"
RUNS_BASE = BASE_DIR / "controller" / "runs"
SLURM_BIN_DIR = Path("/opt/slurm/Ubuntu-20.04/current/bin")
TERMINAL_STATES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slurm_executable(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    return str(SLURM_BIN_DIR / name)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class Emitter:
    """Maintains sequence numbers for NDJSON events."""

    def __init__(self, request_id: str, mirror_path: Optional[Path] = None):
        self.request_id = request_id
        self.seq = 0
        self._mirror = None
        if mirror_path is not None:
            mirror_path.parent.mkdir(parents=True, exist_ok=True)
            self._mirror = mirror_path.open("a", encoding="utf-8")

    def emit(self, event_type: str, **data: Any) -> None:
        self.seq += 1
        payload: Dict[str, Any] = {
            "event_type": event_type,
            "request_id": self.request_id,
            "seq": self.seq,
            "timestamp": utc_now_iso(),
            "data": data,
        }
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        if self._mirror is not None:
            self._mirror.write(line)
            self._mirror.flush()

    def close(self) -> None:
        if self._mirror is not None:
            self._mirror.close()
            self._mirror = None


def parse_json_or_string(raw: Optional[str]) -> Optional[Any]:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        check=False,
    )


def normalize_slurm_state(raw_state: str) -> str:
    """Normalize SLURM state strings to canonical tokens."""
    state = (raw_state or "").strip()
    if not state:
        return "UNKNOWN"

    state = state.split("|", 1)[0].strip()
    if state.endswith("+"):
        state = state[:-1].strip()

    match = re.match(r"^([A-Za-z_]+)", state)
    if not match:
        return "UNKNOWN"
    return match.group(1).upper()


def slurm_state(job_id: str) -> str:
    squeue = run_cmd([slurm_executable("squeue"), "-h", "-j", job_id, "-o", "%T"])
    state = (squeue.stdout or "").strip().splitlines()
    if state:
        return normalize_slurm_state(state[0])

    sacct = run_cmd([slurm_executable("sacct"), "-j", job_id, "-n", "-P", "-o", "State"])
    for line in (sacct.stdout or "").splitlines():
        token = normalize_slurm_state(line)
        if token and token != "UNKNOWN":
            return token
    return "UNKNOWN"


def bool_to_str(value: bool) -> str:
    return "true" if value else "false"


def parse_stdin_json() -> Dict[str, Any]:
    raw = sys.stdin.read().strip()
    if not raw:
        raise ValueError("Expected JSON request on stdin, got empty input")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Request JSON must be an object")
    return data


def validate_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError(
            "run_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ to prevent unsafe paths"
        )
    return run_id


def generate_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{uuid.uuid4().hex[:10]}"


def normalize_single_case(payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(payload.get("case"), dict):
        case = payload["case"]
    elif isinstance(payload.get("input_case"), dict):
        case = payload["input_case"]
    elif isinstance(payload.get("cases"), list):
        cases = payload["cases"]
        if len(cases) != 1:
            raise ValueError("Only one case per request is supported in v0")
        if not isinstance(cases[0], dict):
            raise ValueError("cases[0] must be an object")
        case = cases[0]
    else:
        raise ValueError("Request must provide one case in `case`, `input_case`, or `cases`")

    if "case_id" not in case and "case_id" in payload:
        case["case_id"] = payload["case_id"]

    if "case_id" not in case:
        raise ValueError("Case payload must include `case_id`")

    return case


def config_category(checklist_config: str) -> str:
    if "/all/" in checklist_config:
        return "all"
    if "/grouped/" in checklist_config:
        return "grouped"
    if "/individual/" in checklist_config:
        return "individual"
    return "custom"


@dataclass
class Paths:
    run_dir: Path
    events_path: Path
    request_path: Path
    input_json: Path
    data_dataset_name: str
    output_dir: Path
    ledger_path: Path
    checklist_path: Path
    stats_path: Path
    agent_log_path: Path
    slurm_log_path: Optional[Path]
    document_map_path: Path
    checklist_ndjson_path: Path
    result_payload_path: Path
    manifest_path: Path


def build_paths(
    run_id: str,
    case_id: str,
    model_name: str,
    checklist_config: str,
    max_steps: int,
    resume: bool,
    job_id: Optional[str] = None,
) -> Paths:
    run_dir = RUNS_BASE / run_id
    model_suffix = model_name.split("/")[-1]
    config_suffix = Path(checklist_config).stem
    category = config_category(checklist_config)

    output_base_dir = f"controller/runs/{run_id}/agent_output"
    output_dir = BASE_DIR / output_base_dir / model_suffix / case_id / category / config_suffix
    ledger_path = output_dir / "ledger.jsonl"
    checklist_path = output_dir / "checklist.json"
    stats_path = output_dir / "stats.json"

    log_name = f"{case_id}_{category}_{config_suffix}_steps{max_steps}"
    if resume:
        log_name += "_resume"
    agent_log_path = BASE_DIR / "agent_logs" / model_suffix / case_id / f"{log_name}.log"

    slurm_log_path = None
    if job_id:
        slurm_log_path = BASE_DIR / "agent_logs" / f"legal_agent_test_run-{job_id}.out"

    return Paths(
        run_dir=run_dir,
        events_path=run_dir / "events.ndjson",
        request_path=run_dir / "request.json",
        input_json=run_dir / f"controller_{run_id}.json",
        data_dataset_name=f"controller_{run_id}",
        output_dir=output_dir,
        ledger_path=ledger_path,
        checklist_path=checklist_path,
        stats_path=stats_path,
        agent_log_path=agent_log_path,
        slurm_log_path=slurm_log_path,
        document_map_path=run_dir / "document_map.json",
        checklist_ndjson_path=run_dir / "checklist.ndjson",
        result_payload_path=run_dir / "result_payload.json",
        manifest_path=run_dir / "manifest.json",
    )


def emit_new_steps(
    emitter: Emitter,
    ledger_path: Path,
    read_pos: int,
    seen_steps: Set[int],
    file_identity: Optional[Tuple[int, int]],
) -> Tuple[int, Optional[Tuple[int, int]]]:
    if not ledger_path.exists():
        return read_pos, file_identity

    stat = ledger_path.stat()
    current_identity = (stat.st_dev, stat.st_ino)
    file_size = stat.st_size

    if file_identity is not None and current_identity != file_identity:
        read_pos = 0

    if read_pos > file_size:
        read_pos = 0

    with ledger_path.open("r", encoding="utf-8") as f:
        f.seek(read_pos)
        lines = f.readlines()
        read_pos = f.tell()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = record.get("event", {})
        step = event.get("step")
        if isinstance(step, int) and step not in seen_steps:
            seen_steps.add(step)
            emitter.emit(
                "step_completed",
                step=step,
                tool_name=event.get("tool_name"),
                success=event.get("success"),
            )
    return read_pos, current_identity


def run_smoke(args: argparse.Namespace) -> int:
    if not args.request_id:
        raise ValueError("--request-id is required in smoke mode")
    if args.ticks < 0:
        raise ValueError("--ticks must be >= 0")
    if args.tick_seconds < 0:
        raise ValueError("--tick-seconds must be >= 0")
    if args.fail_at == 0:
        raise ValueError("--fail-at must be -1 or a 1-based heartbeat index")

    emitter = Emitter(args.request_id)
    start = time.monotonic()
    emitter.emit(
        "started",
        mode="smoke",
        ticks=args.ticks,
        tick_seconds=args.tick_seconds,
        fail_at=args.fail_at,
        payload=parse_json_or_string(args.payload),
        pid=os.getpid(),
    )

    for i in range(1, args.ticks + 1):
        time.sleep(args.tick_seconds)
        emitter.emit(
            "heartbeat",
            tick=i,
            ticks_total=args.ticks,
            progress=(i / args.ticks) if args.ticks else 1.0,
        )
        if args.fail_at > 0 and i == args.fail_at:
            emitter.emit(
                "failed",
                mode="smoke",
                error="Synthetic failure requested by --fail-at",
                fail_at=args.fail_at,
                elapsed_seconds=round(time.monotonic() - start, 3),
            )
            return 2

    emitter.emit(
        "completed",
        mode="smoke",
        ticks_emitted=args.ticks,
        elapsed_seconds=round(time.monotonic() - start, 3),
        exit_code=0,
    )
    emitter.close()
    return 0


def run_preprocess(
    emitter: Emitter,
    case: Dict[str, Any],
    model_name: str,
    paths: Paths,
) -> Tuple[str, Path]:
    case_id = str(case["case_id"])
    with paths.input_json.open("w", encoding="utf-8") as f:
        json.dump([case], f, ensure_ascii=False)

    emitter.emit("preprocess_started", case_id=case_id, input_file=str(paths.input_json))
    cmd = [
        PYTHON_BIN,
        str(BASE_DIR / "data_processing.py"),
        str(paths.input_json),
        "--output-dir",
        str(BASE_DIR / "data"),
        "--model",
        model_name,
        "--case-ids",
        case_id,
        "--quiet",
    ]
    proc = run_cmd(cmd, cwd=BASE_DIR)
    if proc.returncode != 0:
        raise RuntimeError(
            f"data_processing.py failed (code={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )

    corpus_path = BASE_DIR / "data" / paths.data_dataset_name / case_id
    if not corpus_path.exists():
        raise RuntimeError(f"Processed corpus path missing: {corpus_path}")

    emitter.emit(
        "preprocess_completed",
        case_id=case_id,
        dataset_name=paths.data_dataset_name,
        corpus_path=str(corpus_path),
    )
    return case_id, corpus_path


def load_document_map(corpus_path: Path) -> Dict[str, Any]:
    """Build deterministic source document -> original doc_id mapping."""
    metadata_path = corpus_path / "metadata.json"
    if not metadata_path.exists():
        return {"by_source_document": {}, "documents": []}

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    docs = metadata.get("documents") or []
    by_source_document: Dict[str, Any] = {}
    documents: List[Dict[str, Any]] = []

    for idx, doc in enumerate(docs):
        source_document = doc.get("name")
        doc_id = doc.get("doc_id")
        if source_document is not None:
            by_source_document[source_document] = doc_id

        documents.append(
            {
                "index": idx,
                "source_document": source_document,
                "doc_id": doc_id,
                "filename": doc.get("filename"),
                "doc_type": doc.get("doc_type"),
                "date": doc.get("date"),
                "token_count": doc.get("token_count"),
            }
        )

    return {
        "by_source_document": by_source_document,
        "documents": documents,
    }


def submit_slurm(
    request: Dict[str, Any],
    case_id: str,
    model_name: str,
    checklist_config: str,
    max_steps: int,
    resume: bool,
    debug: bool,
    output_base_dir: str,
    data_dataset_name: str,
) -> str:
    slurm = request.get("slurm") or {}
    partition = slurm.get("partition") or "nlprx-lab"
    qos = slurm.get("qos") or "short"

    exports = {
        "CASE_ID": case_id,
        "MODEL_NAME": model_name,
        "CHECKLIST_CONFIG": checklist_config,
        "MAX_STEPS": str(max_steps),
        "RESUME": bool_to_str(resume),
        "DEBUG": bool_to_str(debug),
        "OUTPUT_BASE_DIR": output_base_dir,
        "DATA_DIR": data_dataset_name,
    }
    export_blob = "ALL," + ",".join(f"{k}={v}" for k, v in exports.items())

    cmd = [
        slurm_executable("sbatch"),
        "--parsable",
        "--partition",
        partition,
        "--qos",
        qos,
        "--export",
        export_blob,
        str(SBATCH_SCRIPT),
    ]
    proc = run_cmd(cmd, cwd=BASE_DIR)
    if proc.returncode != 0:
        raise RuntimeError(f"sbatch failed (code={proc.returncode}): {(proc.stderr or '').strip()}")

    token = (proc.stdout or "").strip()
    if not token:
        raise RuntimeError("sbatch returned empty output; unable to parse job ID")
    return token.split(";")[0].strip()


def load_json_if_exists(path: Optional[Path]) -> Optional[Any]:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_checklist_ndjson(checklist: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for key, value in checklist.items():
            if isinstance(value, dict):
                row = {
                    "key": key,
                    "extracted": value.get("extracted", []),
                    "last_updated": value.get("last_updated"),
                }
            else:
                row = {"key": key, "value": value}
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def build_artifact_bundle(paths: Paths, run_id: str, document_map: Dict[str, Any]) -> Dict[str, Any]:
    checklist_obj = load_json_if_exists(paths.checklist_path)
    checklist = checklist_obj if isinstance(checklist_obj, dict) else {}

    run_summary_path: Optional[Path] = None
    run_files = sorted(paths.output_dir.glob("run_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if run_files:
        run_summary_path = run_files[0]
    run_summary = load_json_if_exists(run_summary_path)
    stats = load_json_if_exists(paths.stats_path)

    write_json(paths.document_map_path, document_map)
    write_checklist_ndjson(checklist, paths.checklist_ndjson_path)

    payload = {
        "run_id": run_id,
        "output_dir": str(paths.output_dir),
        "checklist_path": str(paths.checklist_path),
        "ledger_path": str(paths.ledger_path),
        "stats_path": str(paths.stats_path),
        "agent_log_path": str(paths.agent_log_path),
        "slurm_log_path": str(paths.slurm_log_path) if paths.slurm_log_path else None,
        "document_map": document_map,
        "checklist": checklist,
        "run_summary": run_summary,
        "run_summary_path": str(run_summary_path) if run_summary_path else None,
        "stats": stats,
    }
    write_json(paths.result_payload_path, payload)

    completion_stats: Dict[str, Any] = {}
    if isinstance(run_summary, dict):
        completion_stats = run_summary.get("completion_stats") or {}
    if not completion_stats:
        total = len(checklist)
        filled = sum(1 for v in checklist.values() if isinstance(v, dict) and (v.get("extracted") or []))
        completion_stats = {"filled": filled, "empty": max(total - filled, 0), "total": total}

    manifest = {
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "artifacts": {
            "events_path": str(paths.events_path),
            "request_path": str(paths.request_path),
            "result_payload_path": str(paths.result_payload_path),
            "checklist_path": str(paths.checklist_path),
            "checklist_ndjson_path": str(paths.checklist_ndjson_path),
            "document_map_path": str(paths.document_map_path),
            "stats_path": str(paths.stats_path),
            "run_summary_path": str(run_summary_path) if run_summary_path else None,
            "slurm_log_path": str(paths.slurm_log_path) if paths.slurm_log_path else None,
            "agent_log_path": str(paths.agent_log_path),
            "output_dir": str(paths.output_dir),
        },
        "completion_stats": completion_stats,
    }
    write_json(paths.manifest_path, manifest)

    return {
        "run_id": run_id,
        "run_dir": str(paths.run_dir),
        "events_path": str(paths.events_path),
        "manifest_path": str(paths.manifest_path),
        "result_payload_path": str(paths.result_payload_path),
        "checklist_path": str(paths.checklist_path),
        "checklist_ndjson_path": str(paths.checklist_ndjson_path),
        "document_map_path": str(paths.document_map_path),
        "stats_path": str(paths.stats_path),
        "run_summary_path": str(run_summary_path) if run_summary_path else None,
        "slurm_log_path": str(paths.slurm_log_path) if paths.slurm_log_path else None,
        "agent_log_path": str(paths.agent_log_path),
        "output_dir": str(paths.output_dir),
        "completion_stats": completion_stats,
    }


def run_slurm_extract(args: argparse.Namespace) -> int:
    emitter = Emitter(args.request_id or "unknown_request")
    try:
        request = parse_stdin_json()
        if "run_id" in request:
            raise ValueError("run_id is controller-generated; do not provide run_id in request")
        run_id = validate_run_id(generate_run_id())

        case = normalize_single_case(request)
        case_id = str(case["case_id"])
        model_name = request.get("model", "unsloth/gpt-oss-20b-BF16")
        checklist_config = request.get("checklist_config", "config/checklist_configs/all/all_26_items.yaml")
        max_steps = int(request.get("max_steps", 300))
        resume = bool(request.get("resume", False))
        debug = bool(request.get("debug", False))

        paths = build_paths(
            run_id=run_id,
            case_id=case_id,
            model_name=model_name,
            checklist_config=checklist_config,
            max_steps=max_steps,
            resume=resume,
            job_id=None,
        )

        if paths.run_dir.exists():
            raise ValueError(f"run_id already exists: {paths.run_dir}")
        paths.run_dir.mkdir(parents=True, exist_ok=False)

        emitter = Emitter(run_id, mirror_path=paths.events_path)
        emitter.emit("started", mode="slurm_extract", pid=os.getpid(), run_id=run_id)

        write_json(paths.request_path, request)

        emitter.emit(
            "request_validated",
            run_id=run_id,
            case_id=case_id,
            model=model_name,
            checklist_config=checklist_config,
            max_steps=max_steps,
            run_dir=str(paths.run_dir),
        )

        _, corpus_path = run_preprocess(emitter, case, model_name, paths)
        document_map = load_document_map(corpus_path)
        emitter.emit("document_map_ready", run_id=run_id, document_count=len(document_map.get("documents", [])))

        output_base_dir = f"controller/runs/{run_id}/agent_output"
        job_id = submit_slurm(
            request=request,
            case_id=case_id,
            model_name=model_name,
            checklist_config=checklist_config,
            max_steps=max_steps,
            resume=resume,
            debug=debug,
            output_base_dir=output_base_dir,
            data_dataset_name=paths.data_dataset_name,
        )

        paths = build_paths(
            run_id=run_id,
            case_id=case_id,
            model_name=model_name,
            checklist_config=checklist_config,
            max_steps=max_steps,
            resume=resume,
            job_id=job_id,
        )

        emitter.emit(
            "slurm_submitted",
            run_id=run_id,
            job_id=job_id,
            output_dir=str(paths.output_dir),
            ledger_path=str(paths.ledger_path),
            slurm_log_path=str(paths.slurm_log_path) if paths.slurm_log_path else None,
        )

        poll_seconds = max(args.poll_seconds, 0.5)
        max_wait_seconds = max(args.max_wait_seconds, 10)
        start = time.monotonic()
        last_state = None

        if paths.ledger_path.exists():
            st = paths.ledger_path.stat()
            ledger_pos = st.st_size
            ledger_identity: Optional[Tuple[int, int]] = (st.st_dev, st.st_ino)
        else:
            ledger_pos = 0
            ledger_identity = None
        seen_steps: Set[int] = set()

        while True:
            state = slurm_state(job_id)
            if state != last_state:
                emitter.emit("slurm_state", run_id=run_id, job_id=job_id, state=state)
                last_state = state

            ledger_pos, ledger_identity = emit_new_steps(
                emitter,
                paths.ledger_path,
                ledger_pos,
                seen_steps,
                ledger_identity,
            )

            if state in TERMINAL_STATES:
                break

            if time.monotonic() - start > max_wait_seconds:
                run_cmd([slurm_executable("scancel"), job_id])
                emitter.emit("failed", run_id=run_id, error="Controller timed out waiting for SLURM job", job_id=job_id)
                return 3

            time.sleep(poll_seconds)

        artifact_bundle = build_artifact_bundle(paths, run_id=run_id, document_map=document_map)
        if last_state == "COMPLETED":
            emitter.emit("completed", job_id=job_id, state=last_state, **artifact_bundle)
            return 0

        emitter.emit("failed", job_id=job_id, state=last_state, **artifact_bundle)
        return 4
    except Exception as exc:
        emitter.emit(
            "failed",
            error=str(exc),
            exception_type=type(exc).__name__,
            traceback=traceback.format_exc(),
            exit_code=1,
        )
        return 1
    finally:
        emitter.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NDJSON controller for smoke and SLURM extraction")
    parser.add_argument(
        "--mode",
        choices=["smoke", "slurm_extract"],
        default="smoke",
        help="Controller mode (default: smoke)",
    )
    parser.add_argument("--request-id", help="Request identifier (required for smoke mode)")

    # Smoke options
    parser.add_argument("--ticks", type=int, default=5, help="Number of heartbeat events to emit")
    parser.add_argument("--tick-seconds", type=float, default=1.0, help="Seconds between heartbeat events")
    parser.add_argument(
        "--fail-at",
        type=int,
        default=-1,
        help="1-based heartbeat index that should trigger a synthetic failure",
    )
    parser.add_argument(
        "--payload",
        default=None,
        help="Optional JSON string (or plain text) to echo in the started event",
    )

    # SLURM mode options
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="SLURM poll interval")
    parser.add_argument(
        "--max-wait-seconds",
        type=float,
        default=6 * 60 * 60,
        help="Maximum wait before controller cancels the job",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.mode == "smoke":
            return run_smoke(args)
        return run_slurm_extract(args)
    except KeyboardInterrupt:
        request_id = args.request_id or "unknown_request"
        emitter = Emitter(request_id)
        emitter.emit("failed", error="Interrupted by keyboard signal", exit_code=130)
        emitter.close()
        return 130
    except Exception as exc:  # pragma: no cover - orchestration utility
        request_id = args.request_id or "unknown_request"
        emitter = Emitter(request_id)
        emitter.emit(
            "failed",
            error=str(exc),
            exception_type=type(exc).__name__,
            traceback=traceback.format_exc(),
            exit_code=1,
        )
        emitter.close()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
