"""Extract all Qwen2-Audio decoder layers for the four probe checkpoints.

Run with the existing MTP Python environment. Use --plan to inspect the job list
on CPU. Each selected prompt mode gets one foreground worker and one GPU lease.
"""

import argparse
import csv
from dataclasses import dataclass, replace
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time


WORKSPACE = Path(__file__).resolve().parent
HOME = Path.home()
HISTORICAL_PROJECT = HOME / "minimal_probe_selection"
ARCHIVE = HISTORICAL_PROJECT / "out" / "qwen"
PINNED_CODE = HISTORICAL_PROJECT / ".cache" / "icl_8b0e532"
MODEL_CACHE = HOME / ".cache" / "huggingface" / "probe-hub"
SHARED_DATA = Path("/home/aneeraj/data")
SHARED_CHECKPOINTS = Path("/home/aneeraj/training/symbol_training/checkpoints")

CHECKPOINTS = ("it", "symbol", "dg_sym", "dg_flip")
MODES = ("original", "symbolic", "flipped")
LAYERS = tuple(range(1, 33))
HIDDEN_SIZE = 4096
POOLS = (
    ("hvb", "probe_train"),
    ("hvb", "test"),
    ("cremad", "probe_train"),
    ("cremad", "test"),
    ("minds14_en", "probe_val"),
    ("skit_s2i", "test"),
    ("ravdess_song", "test"),
    ("minds14_fr", "test"),
    ("minds14_ko", "test"),
    ("meld_emotion", "test"),
    ("voxceleb", "test"),
)
CSV_COLUMNS = (
    "split", "row", "truth", "answer", "prediction", "valid", "correct",
    "n_gen", "logprob_mean", "logprob_min", "prompt_len", "position", "mismatches",
)


@dataclass(frozen=True)
class Pool:
    task: str
    name: str
    split: str
    rows: tuple[int, ...]
    truths: tuple[str, ...]


def owned_path(path):
    """Check containment and ownership without following links outside home."""
    path = Path(os.path.abspath(path.expanduser()))
    if not path.is_relative_to(HOME):
        raise ValueError(f"Provide a file or directory inside {HOME}: {path}")
    current = HOME
    for part in path.relative_to(HOME).parts:
        current /= part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError(f"Expected a directly owned path with no symlinks: {current}")
    return path


def input_path(path, shared_root):
    """Accept an owned input or a read-only path within the approved shared root."""
    path = Path(os.path.abspath(path.expanduser()))
    if path.is_relative_to(HOME):
        return owned_path(path)
    if path.is_relative_to(shared_root):
        resolved = path.resolve(strict=True)
        if resolved.is_relative_to(shared_root):
            return resolved
    raise ValueError(f"Input must be inside {HOME} or {shared_root}: {path}")


def configure_imports():
    # The original data.py imports the pinned prompt configs and symbol generator.
    owned_path(PINNED_CODE)
    owned_path(MODEL_CACHE)
    sys.path[:0] = [str(PINNED_CODE), str(HISTORICAL_PROJECT)]
    sys.dont_write_bytecode = True
    os.environ.update(
        HF_HUB_CACHE=str(MODEL_CACHE),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )


def read_saved_answers(directory):
    path = owned_path(directory / "answers.csv")
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        return list(reader)


def select_pools(args, task_settings):
    pools = []
    for task, name in POOLS:
        if (args.task and task != args.task) or (args.pool and name != args.pool):
            continue
        split, expected = task_settings[task]["pools"][name]
        saved = read_saved_answers(ARCHIVE / "it" / "original" / task / name)
        ids = [int(row["row"]) for row in saved]
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f"Unexpected membership in the archived {task}/{name} pool")
        if any(row["split"] != split for row in saved) or min(ids) < 0:
            raise ValueError(f"Unexpected dataset split or row ID in {task}/{name}")
        pools.append(Pool(task, name, split, tuple(ids), tuple(row["truth"] for row in saved)))
    if not pools:
        raise ValueError("The task and pool filters selected no recordings")
    return pools


def check_dataset_path(root, folder, split):
    path = input_path(root / f"{folder}_{split}_5fewshots", SHARED_DATA)
    input_path(path / "dataset_info.json", SHARED_DATA)
    state_path = input_path(path / "state.json", SHARED_DATA)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for shard in state["_data_files"]:
        input_path(path / shard["filename"], SHARED_DATA)
    return path


def decode_audio(feature, audio, dataset_path):
    if audio["bytes"] is None:
        if not audio["path"] or "://" in audio["path"] or "::" in audio["path"]:
            raise ValueError("Audio must be embedded or stored in an approved local input path")
        path = input_path(dataset_path / audio["path"], SHARED_DATA)
        audio = {**audio, "path": str(path)}
    return feature.decode_example(audio)


def extract_pool(output_root, checkpoint, mode, pool, dataset_path, limit, processor, net, layers):
    import data
    import datasets
    import model
    import numpy as np

    start = time.monotonic()
    historical = ARCHIVE / checkpoint / mode / pool.task / pool.name
    saved = read_saved_answers(historical)
    membership = [(int(row["row"]), row["split"], row["truth"]) for row in saved]
    expected = [(row, pool.split, truth) for row, truth in zip(pool.rows, pool.truths)]
    if membership != expected:
        raise ValueError(f"Archived candidate does not match the reference pool: {historical}")

    cfg = data.task_config(pool.task)
    mapping = data.label_mapping(pool.task, mode, processor.tokenizer)
    template = data.render_template(pool.task, mapping)
    dataset = datasets.load_from_disk(str(dataset_path))
    dataset = dataset.select_columns(["audio", cfg.completion_key])
    audio_feature = dataset.features["audio"]
    dataset = dataset.cast_column("audio", replace(audio_feature, decode=False))

    selected = saved[:limit]
    output = output_root / checkpoint / mode / pool.task / pool.name
    output.parent.mkdir(parents=True, exist_ok=True)
    answer_changes = invalid = 0
    overlap_error = None
    # Publish one directory only after its CSV, states and metadata are complete.
    with tempfile.TemporaryDirectory(prefix=f".{pool.name}-", dir=output.parent) as temp_dir:
        temp = Path(temp_dir)
        states = np.lib.format.open_memmap(
            temp / "states.npy", mode="w+", dtype=np.float16,
            shape=(len(LAYERS), len(selected), HIDDEN_SIZE),
        )
        with (temp / "answers.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for position, old in enumerate(selected):
                row = int(old["row"])
                item = dataset[row]
                truth = data.target(cfg, item[cfg.completion_key])
                if str(truth) != old["truth"]:
                    raise ValueError(f"Reference label changed for {pool.task}/{pool.name} row {row}")
                audio = decode_audio(audio_feature, item["audio"], dataset_path)
                inputs = model.build_inputs("qwen", processor, template, audio)
                result = model.answer_and_states(net, layers, processor.tokenizer, inputs, cfg.max_new_tokens)
                prediction, valid, correct = data.grade(pool.task, mapping, result["answer"], truth)
                vectors = result["states"]
                if vectors.shape != (len(LAYERS), HIDDEN_SIZE):
                    raise ValueError(f"Unexpected hidden-state shape at row {row}: {vectors.shape}")
                states[:, position] = vectors
                answer_changes += result["answer"] != old["answer"]
                invalid += not valid
                logprobs = result["logprobs"]
                writer.writerow({
                    "split": pool.split,
                    "row": row,
                    "truth": truth,
                    "answer": result["answer"],
                    "prediction": prediction,
                    "valid": valid,
                    "correct": correct,
                    "n_gen": result["n_gen"],
                    "logprob_mean": np.mean(logprobs) if logprobs else None,
                    "logprob_min": np.min(logprobs) if logprobs else None,
                    "prompt_len": result["prompt_len"],
                    "position": result["position"],
                    "mismatches": result["mismatches"],
                })
        if limit is not None:
            old_meta = json.loads(owned_path(historical / "meta.json").read_text(encoding="utf-8"))
            old_states = np.load(owned_path(historical / "states.npy"), mmap_mode="r", allow_pickle=False)
            axes = [LAYERS.index(layer) for layer in old_meta["layers"]]
            differences = states[axes].astype(np.float32) - old_states[:, :len(selected)].astype(np.float32)
            overlap_error = np.max(np.abs(differences))
        states.flush()
        del states
        seconds = round(time.monotonic() - start)
        (temp / "meta.json").write_text(json.dumps({
            "layers": LAYERS, "rows": len(selected), "split": pool.split, "seconds": seconds,
        }) + "\n", encoding="utf-8")
        temp.rename(output)

    print(
        f"{checkpoint}/{mode}/{pool.task}/{pool.name}: {len(selected)} rows, "
        f"{invalid} invalid, {answer_changes} answers differ from archive, {seconds} sec",
        flush=True,
    )
    if overlap_error is not None:
        print(f"  Maximum absolute difference on the eight shared layers: {overlap_error:.6g}", flush=True)


def extract_mode(mode, checkpoints, pools, data_paths, checkpoint_root, output_root, limit):
    import gpu

    gpu.GPU_CAP = min(gpu.GPU_CAP, 3)
    gpu.lease()  # Set CUDA_VISIBLE_DEVICES before importing model or torch.
    try:
        # Bind to the leased physical card regardless of CUDA's device ordering.
        devices = dict(gpu.query("--query-gpu=index,uuid"))
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[os.environ["CUDA_VISIBLE_DEVICES"]]
        import data
        import model

        model.CHECKPOINT_DIR = str(checkpoint_root)
        model.LAYER_STRIDE = 1
        processor = data.load_processor("qwen")
        for checkpoint in checkpoints:
            print(f"Loading {checkpoint} for {mode}", flush=True)
            net, layers = model.load_model("qwen", checkpoint)
            if tuple(model.stored_layers(layers)) != LAYERS or net.config.text_config.hidden_size != HIDDEN_SIZE:
                raise ValueError("Expected 32 Qwen decoder layers of width 4096")
            for pool in pools:
                path = data_paths[(pool.task, pool.name)]
                extract_pool(output_root, checkpoint, mode, pool, path, limit, processor, net, layers)
            del net, layers
    finally:
        gpu.release()


def run_workers(modes, worker_args):
    # Spawn fresh interpreters so each has exactly one CUDA device visible.
    context = mp.get_context("spawn")
    active = {}
    try:
        for mode in modes:
            worker = context.Process(target=extract_mode, args=(mode, *worker_args), name=mode)
            worker.start()
            active[worker.sentinel] = worker
        while active:
            for sentinel in wait(active):
                worker = active.pop(sentinel)
                worker.join()
                if worker.exitcode != 0:
                    raise SystemExit(f"The {worker.name} worker exited with status {worker.exitcode}")
    finally:
        for worker in active.values():
            if worker.is_alive():
                worker.terminate()
        for worker in active.values():
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Read-only root of the original datasets")
    parser.add_argument("--checkpoint-root", type=Path, help="Read-only root of the historical adapter tree")
    parser.add_argument("--run-name", default="all_layers", help="Fresh directory name under out/")
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, help="Run just one checkpoint")
    parser.add_argument("--mode", choices=MODES, help="Run just one prompt mode")
    parser.add_argument("--task", choices=tuple(dict.fromkeys(task for task, _ in POOLS)))
    parser.add_argument("--pool", choices=("probe_train", "probe_val", "test"))
    parser.add_argument("--limit", type=int, help="Pilot with at most this many rows per pool")
    parser.add_argument("--plan", action="store_true", help="Print the job plan and check supplied inputs on CPU")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.run_name or args.run_name in {".", ".."} or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a single directory name")

    configure_imports()
    from settings import CHECKPOINTS as ARCHIVED_CHECKPOINTS, TASKS

    checkpoints = (args.checkpoint,) if args.checkpoint else CHECKPOINTS
    modes = (args.mode,) if args.mode else MODES
    pools = select_pools(args, TASKS)
    run_root = WORKSPACE / "out" / args.run_name
    output_root = run_root / "qwen"
    answers = sum(len(pool.rows[:args.limit]) for pool in pools) * len(checkpoints) * len(modes)
    state_bytes = answers * len(LAYERS) * HIDDEN_SIZE * 2
    print(f"Checkpoints: {', '.join(checkpoints)}\nPrompt modes: {', '.join(modes)}")
    for pool in pools:
        print(f"  {pool.task}/{pool.name}: {len(pool.rows[:args.limit])} recordings")
    output_count = len(checkpoints) * len(modes) * len(pools)
    state_size = f"{state_bytes / 2**30:.2f} GiB" if state_bytes >= 2**30 else f"{state_bytes / 2**20:.2f} MiB"
    print(f"Output folders: {output_count}. Candidate answers: {answers:,}. Hidden states: {state_size}.")
    print(f"Up to {len(modes)} GPU workers, subject to the shared account lease\nOutput: {output_root}", flush=True)
    if args.plan and args.data_root is None and args.checkpoint_root is None:
        return

    if args.data_root is None or args.checkpoint_root is None:
        parser.error("Extraction requires --data-root and --checkpoint-root")
    if not __debug__:
        parser.error("Run without Python -O so the historical checkpoint checks are active")
    try:
        data_root = input_path(args.data_root, SHARED_DATA)
        checkpoint_root = input_path(args.checkpoint_root, SHARED_CHECKPOINTS)
        for checkpoint in checkpoints:
            relative_path, _ = ARCHIVED_CHECKPOINTS["qwen"][checkpoint]
            input_path(checkpoint_root / relative_path, SHARED_CHECKPOINTS)
        data_paths = {
            (pool.task, pool.name): check_dataset_path(data_root, TASKS[pool.task]["folder"], pool.split)
            for pool in pools
        }
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.error(
            f"Missing extraction input at {error.filename}. "
            "Pass existing directories with --data-root and --checkpoint-root."
        )
    except ValueError as error:
        parser.error(str(error))
    if args.plan:
        print(f"Read-only preflight passed for {len(data_paths)} dataset splits and {len(checkpoints)} adapters.")
        return
    run_root.parent.mkdir(exist_ok=True)
    owned_path(run_root.parent)
    if shutil.disk_usage(run_root.parent).free < state_bytes:
        raise RuntimeError("Insufficient available disk space for the hidden states")
    run_root.mkdir()  # Refuse to add files to an existing run.
    cache = run_root / ".cache"
    cache.mkdir()
    os.environ.update(
        HF_HOME=str(cache),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        XDG_CACHE_HOME=str(cache),
        TMPDIR=str(cache),
        MPLCONFIGDIR=str(cache / "matplotlib"),
        TRITON_CACHE_DIR=str(cache / "triton"),
    )
    run_workers(modes, (checkpoints, pools, data_paths, checkpoint_root, output_root, args.limit))


if __name__ == "__main__":
    main()
