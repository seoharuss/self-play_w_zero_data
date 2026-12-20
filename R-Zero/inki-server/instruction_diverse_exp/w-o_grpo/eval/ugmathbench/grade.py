"""Run the unchanged official per-item rule grader with hard process timeouts."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import multiprocessing as mp
from pathlib import Path
import random
import time

from common import (JUDGE_TIMEOUT_SECONDS, PRECISION, atomic_json, digest, key,
                    load_official_grader, read_json)


def worker(connection):
    try:
        grade = load_official_grader()
        connection.send({"ready": True})
    except Exception as error:
        connection.send({"ready": False, "error": repr(error)})
        return
    while True:
        try:
            item = connection.recv()
        except EOFError:
            return
        if item is None:
            return
        try:
            # Stable expression-comparison probes, independent of worker/resume order.
            random.seed(123)
            result = grade(item, precision=PRECISION)
            connection.send({"result": (bool(result[0]), result[1], result[2])})
        except BaseException as error:
            connection.send({"error": repr(error)})


def stop_worker(process, connection):
    connection.close()
    if process.is_alive():
        process.terminate()
    process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join(timeout=2)


def start_worker():
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker, args=(child,))
    process.start()
    child.close()
    if not parent.poll(90):
        stop_worker(process, parent)
        raise RuntimeError("Official grader initialization timed out")
    try:
        status = parent.recv()
    except EOFError:
        stop_worker(process, parent)
        raise RuntimeError("Official grader exited during initialization") from None
    if not status.get("ready"):
        stop_worker(process, parent)
        raise RuntimeError(f"Official grader could not start: {status}")
    return process, parent


def grade_partition(rank, items, directory):
    folder = directory / f"worker{rank}"
    folder.mkdir(parents=True, exist_ok=True)
    existing = [int(p.stem.removeprefix("batch")) for p in folder.glob("batch*.json")]
    batch_index = max(existing, default=-1) + 1
    buffer, result_rows = [], []
    process = connection = None
    try:
        for index, item in enumerate(items):
            if process is None:
                process, connection = start_worker()
            started = time.monotonic()
            status, error = "ok", None
            try:
                connection.send(item)
                if connection.poll(JUDGE_TIMEOUT_SECONDS):
                    reply = connection.recv()
                    if "result" in reply:
                        correct, gt, pred = reply["result"]
                    else:
                        correct, gt, pred = False, None, None
                        status, error = "error", reply["error"]
                else:
                    correct, gt, pred = False, None, None
                    status = "timeout"
            except (EOFError, BrokenPipeError, OSError) as exc:
                correct, gt, pred = False, None, None
                status, error = "error", repr(exc)
            if status != "ok":
                stop_worker(process, connection)
                process = connection = None
            row = {field: item[field] for field in ("id", "version", "subject", "topic", "subtopic", "level")}
            row.update(correctness=bool(correct), normalized_gt=gt, extracted_answer=pred,
                       completion_sha256=digest(item["completion"].encode()), grading_status=status,
                       grading_seconds=time.monotonic() - started)
            if error:
                row["grading_error"] = error
            buffer.append(row)
            result_rows.append(row)
            if len(buffer) == 64 or index + 1 == len(items):
                atomic_json(folder / f"batch{batch_index:04d}.json", buffer)
                batch_index += 1
                buffer = []
                print(f"grader={rank} saved={index + 1}/{len(items)}", flush=True)
    finally:
        if process is not None:
            stop_worker(process, connection)
    return result_rows


def grade_all(responses, output, workers=12):
    source = {key(item): item for item in responses}
    if len(source) != len(responses):
        raise ValueError("Duplicate response IDs")
    cached = {}
    directory = Path(output) / "grades"
    for path in sorted(directory.glob("worker*/batch*.json")):
        for row in read_json(path):
            k = key(row)
            if k not in source or k in cached:
                raise ValueError(f"Unexpected or duplicate saved grade: {k}")
            if row["completion_sha256"] != digest(source[k]["completion"].encode()):
                raise ValueError(f"Saved grade belongs to a different completion: {k}")
            cached[k] = row
    pending = [item for item in responses if key(item) not in cached]
    print(f"Official grading: cached={len(cached)}, pending={len(pending)}, workers={workers}", flush=True)
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(grade_partition, rank, pending[rank::workers], directory)
                       for rank in range(workers) if pending[rank::workers]]
            for future in futures:
                for row in future.result():
                    cached[key(row)] = row
    if set(cached) != set(source):
        raise ValueError("Grading did not cover every variant")
    rows = [cached[key(item)] for item in responses]
    print(f"Grading status: {dict(Counter(row['grading_status'] for row in rows))}", flush=True)
    return rows
