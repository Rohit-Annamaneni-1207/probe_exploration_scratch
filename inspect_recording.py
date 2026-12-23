import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


CANDIDATE_ORDER = ("original", "symbolic", "flipped")


def parse_bool(value, column_name):
    """Parse CSV booleans explicitly—never use bool("False")."""
    text = str(value).strip().lower()

    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False

    raise ValueError(
        f"Could not parse {column_name}={value!r} as a boolean"
    )


def read_answers(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)

    required = {
        "row",
        "prediction",
        "truth",
        "valid",
        "correct",
        "logprob_mean",
    }
    missing = required - set(columns)

    if missing:
        raise ValueError(
            f"{path} is missing columns: {sorted(missing)}\n"
            f"Available columns: {columns}"
        )

    return columns, rows


def make_row_index(rows, path):
    """Map dataset row IDs to their zero-based CSV positions."""
    index = {}

    for csv_position, record in enumerate(rows):
        row_id = str(record["row"]).strip()

        if row_id in index:
            raise ValueError(
                f"Duplicate row ID {row_id!r} in {path}"
            )

        index[row_id] = csv_position

    return index


def find_layer_axis(meta, requested_layer, number_of_saved_layers):
    """
    Find which axis-0 position corresponds to the requested model layer.

    Expected examples:
        {"layers": [4, 8, ..., 32]}
        {"saved_layers": [4, 8, ..., 32]}
        {"layer_to_axis": {"4": 0, ..., "32": 7}}
    """
    list_keys = (
        "layers",
        "saved_layers",
        "layer_indices",
        "layer_numbers",
        "layer_nums",
        "hidden_layers",
    )

    for key in list_keys:
        value = meta.get(key)

        if isinstance(value, list):
            try:
                layers = [int(layer) for layer in value]
            except (TypeError, ValueError):
                continue

            if len(layers) != number_of_saved_layers:
                continue

            if requested_layer in layers:
                return layers.index(requested_layer), layers

    mapping_keys = ("layer_to_axis", "layer_map", "layer_mapping")

    for key in mapping_keys:
        value = meta.get(key)

        if not isinstance(value, dict):
            continue

        string_key = str(requested_layer)

        if string_key in value:
            axis = int(value[string_key])
            return axis, value

        if requested_layer in value:
            axis = int(value[requested_layer])
            return axis, value

    raise ValueError(
        f"Could not map model layer {requested_layer} to the states.npy "
        f"axis using meta.json.\n"
        f"meta.json keys: {sorted(meta.keys())}\n"
        f"First states.npy dimension: {number_of_saved_layers}"
    )


def load_candidate(feature_root, task, pool, mode, layer):
    directory = feature_root / "it" / mode / task / pool
    answers_path = directory / "answers.csv"
    states_path = directory / "states.npy"
    meta_path = directory / "meta.json"

    missing = [
        path for path in (answers_path, states_path, meta_path)
        if not path.is_file()
    ]

    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(
            f"Missing files for candidate {mode!r}:\n{formatted}"
        )

    columns, rows = read_answers(answers_path)
    row_index = make_row_index(rows, answers_path)

    # Memory mapping avoids loading the entire hidden-state file into RAM.
    states = np.load(states_path, mmap_mode="r")

    if states.ndim != 3:
        raise ValueError(
            f"Expected {states_path} to have 3 dimensions "
            f"[saved layers, CSV rows, hidden dimension], "
            f"but found shape {states.shape}"
        )

    if states.shape[1] != len(rows):
        raise ValueError(
            f"Row mismatch for {mode}: answers.csv has {len(rows)} rows, "
            f"but states.npy has {states.shape[1]} recording positions"
        )

    with meta_path.open("r", encoding="utf-8") as file:
        meta = json.load(file)

    layer_axis, saved_layers = find_layer_axis(
        meta=meta,
        requested_layer=layer,
        number_of_saved_layers=states.shape[0],
    )

    return {
        "directory": directory,
        "columns": columns,
        "rows": rows,
        "row_index": row_index,
        "states": states,
        "layer_axis": layer_axis,
        "saved_layers": saved_layers,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect one aligned IT/HVB recording."
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        required=True,
        help="Root containing <checkpoint>/<mode>/<task>/<pool>/",
    )
    parser.add_argument(
        "--task",
        default="hvb",
        help="Task directory name under each mode (default: hvb)",
    )
    parser.add_argument(
        "--pool",
        default="probe_train",
        help="Saved pool directory name (default: probe_train)",
    )
    parser.add_argument(
        "--row",
        default=None,
        help="Optional dataset row ID. Otherwise, use the first common row.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=32,
        help="Model layer to inspect (default: 32)",
    )
    args = parser.parse_args()

    candidates = {}

    for mode in CANDIDATE_ORDER:
        candidates[mode] = load_candidate(
            feature_root=args.feature_root,
            task=args.task,
            pool=args.pool,
            mode=mode,
            layer=args.layer,
        )

    common_rows = set(candidates[CANDIDATE_ORDER[0]]["row_index"])

    for mode in CANDIDATE_ORDER[1:]:
        common_rows &= set(candidates[mode]["row_index"])

    if not common_rows:
        raise ValueError(
            "The three candidate files have no common row IDs."
        )

    if args.row is not None:
        chosen_row = str(args.row).strip()

        if chosen_row not in common_rows:
            raise ValueError(
                f"Requested row {chosen_row!r} is not present in all "
                f"three candidates."
            )
    else:
        # Preserve the original candidate's CSV order.
        chosen_row = next(
            row_id
            for row_id in candidates["original"]["row_index"]
            if row_id in common_rows
        )

    print("=== Candidate files ===")

    for mode in CANDIDATE_ORDER:
        item = candidates[mode]
        print(f"\n{mode}:")
        print(f"  directory:    {item['directory']}")
        print(f"  CSV rows:     {len(item['rows'])}")
        print(f"  CSV columns:  {item['columns']}")
        print(f"  states shape: {item['states'].shape}")
        print(f"  layer axis:   layer {args.layer} -> axis {item['layer_axis']}")
        print(f"  saved layers: {item['saved_layers']}")

    print("\n=== Alignment ===")
    print(f"Rows common to all three candidates: {len(common_rows)}")

    for mode in CANDIDATE_ORDER:
        unmatched = candidates[mode]["row_index"].keys() - common_rows
    if unmatched:
        print(f"  {mode}: {len(unmatched)} row IDs missing from another candidate")

    print(f"Selected dataset row: {chosen_row!r}")
    print("CSV positions below are zero-based.")

    inspected = []

    for mode in CANDIDATE_ORDER:
        item = candidates[mode]
        csv_position = item["row_index"][chosen_row]
        record = item["rows"][csv_position]

        valid = parse_bool(record["valid"], "valid")
        saved_correct = parse_bool(record["correct"], "correct")

        # An invalid decoded answer must count as wrong.
        effective_correct = valid and saved_correct

        try:
            logprob_mean = float(record["logprob_mean"])
        except ValueError as error:
            raise ValueError(
                f"{mode} row {chosen_row}: invalid logprob_mean "
                f"{record['logprob_mean']!r}"
            ) from error

        if valid and not math.isfinite(logprob_mean):
            raise ValueError(
                f"{mode} row {chosen_row} is valid but has non-finite "
                f"logprob_mean={logprob_mean}"
            )

        vector = np.asarray(
            item["states"][
                item["layer_axis"],
                csv_position,
                :,
            ]
        )

        result = {
            "candidate": mode,
            "csv_position": csv_position,
            "split": record.get("split"),
            "prediction": record["prediction"],
            "truth": record["truth"],
            "valid": valid,
            "correct_in_csv": saved_correct,
            "effective_correct": effective_correct,
            "logprob_mean": logprob_mean,
            "vector_shape": vector.shape,
        }
        inspected.append(result)

        print(f"\nCandidate: {mode}")
        print(f"  CSV position:      {csv_position}")
        print(f"  split:             {record.get('split')!r}")
        print(f"  decoded output:    {record['prediction']!r}")
        print(f"  reference truth:   {record['truth']!r}")
        print(f"  valid:             {valid}")
        print(f"  correct in CSV:    {saved_correct}")
        print(f"  effective correct: {effective_correct}")
        print(f"  logprob_mean:      {logprob_mean}")
        print(f"  vector shape:      {vector.shape}")

    truths = {item["truth"] for item in inspected}
    splits = {
        item["split"]
        for item in inspected
        if item["split"] is not None
    }
    vector_shapes = {item["vector_shape"] for item in inspected}

    if len(truths) != 1:
        raise ValueError(
            f"Reference labels disagree across candidates: {truths}"
        )

    if len(splits) > 1:
        raise ValueError(
            f"Split values disagree across candidates: {splits}"
        )

    if len(vector_shapes) != 1:
        raise ValueError(
            f"Hidden-vector shapes disagree: {vector_shapes}"
        )

    print("\n=== Checks ===")
    print("[PASS] The selected row exists in all three candidate files.")
    print("[PASS] The reference truth agrees across candidates.")
    print("[PASS] The split value agrees across candidates.")
    print("[PASS] CSV positions correctly index the recording axis.")
    print(f"[PASS] Layer {args.layer} vectors have shape "
          f"{next(iter(vector_shapes))}.")
    print("[PASS] Every valid candidate has a finite logprob_mean.")


if __name__ == "__main__":
    main()