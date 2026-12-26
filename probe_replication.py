"""Within-task correctness experiments. One run always trains on one task and checkpoint."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

FEATURES = Path("out/all_layers/qwen")
METADATA = Path.home() / "inputs/datasets"
OUTPUT = Path("out/probe_quality/replication")
CHECKPOINTS = ("it", "symbol", "dg_sym", "dg_flip")
# Task -> (feature pool, local dataset prefix, grouping field)
TASKS = {
    "hvb": ("probe_train", "asapp/slue-phase-2_hvb", "speaker_id"),
    "cremad": ("probe_train", "cremad", "actor_id"),
    "minds14_en": ("probe_val", "minds14_en", "id"),
    "skit_s2i": ("test", "skit_s2i", "speaker_id"),
    "ravdess_song": ("test", "ravdess_song", "actor_id"),
    "minds14_fr": ("test", "minds14_fr", "id"),
    "minds14_ko": ("test", "minds14_ko", "id"),
    "meld_emotion": ("test", "meld", "unique_id"),
    "voxceleb": ("test", "asapp/slue_voxceleb", "speaker_id"),
}
LAYERS = tuple(range(1, 33))
C_VALUES = (0.0001, 0.001, 0.01, 0.1, 1.0)
SEED = 42
VERSION = 1


@dataclass
class Case:
    task: str
    checkpoint: str
    folder: Path
    data: pd.DataFrame
    folds: list
    reason: str = ""

    @property
    def y(self):
        return self.data["correct"].to_numpy(dtype=int)

    @property
    def token(self):
        return self.data["logprob_mean"].to_numpy(dtype=float)

    @property
    def sizes(self):
        if self.reason:
            return []
        options = []
        for n in (50, 100, 200):
            if all(len(fit) > n and np.unique(self.y[fit[:n]]).size == 2
                   for fit, _, _ in self.folds):
                options.append(n)
        return [*options, "all"]


def _metadata(task, row_ids):
    pool, prefix, field = TASKS[task]
    source = "test" if pool == "test" else "validation"
    folder = METADATA / f"{prefix}_{source}_5fewshots"
    columns = [field, "issue_id"] if task == "hvb" else [field]
    shards = json.loads((folder / "state.json").read_text())["_data_files"]
    parts = []
    for shard in shards:
        with pa.memory_map(str(folder / shard["filename"]), "r") as file:
            parts.append(pa.ipc.open_stream(file).read_all().select(columns))
    meta = pa.concat_tables(parts).take(row_ids.to_numpy()).to_pandas()
    if task == "meld_emotion":
        meta["group"] = meta[field].str.extract(r"^(meld_dia[0-9]+)_utt[0-9]+$", expand=False)
    else:
        meta["group"] = meta[field]
    if meta.isna().any().any():
        raise ValueError(f"Missing group IDs for {task}")
    return meta


def _split(data, blocks, k):
    test, val = blocks[k], blocks[(k + 1) % len(blocks)]
    fit = np.setdiff1d(data.index, np.r_[test, val])
    if "issue_id" in data:
        issue = data["issue_id"]
        val = val[~issue.iloc[val].isin(issue.iloc[test]).to_numpy()]
        fit = fit[~issue.iloc[fit].isin(issue.iloc[np.r_[test, val]]).to_numpy()]
    for field in ("row", "group", "issue_id"):
        if field in data:
            a, b, c = (set(data.loc[ids, field]) for ids in (fit, val, test))
            assert not (a & b or a & c or b & c), field
    return np.random.default_rng(SEED + k).permutation(fit), val, test


def prepare(task, checkpoint):
    """Build the partitions once. Validity is specific to this checkpoint."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(checkpoint)
    pool, _, field = TASKS[task]
    folder = FEATURES / checkpoint / "original" / task / pool
    answers = pd.read_csv(folder / "answers.csv", dtype={"valid": "boolean", "correct": "boolean"})
    assert answers["row"].is_unique and not answers[["row", "valid", "correct"]].isna().any().any()
    assert answers["split"].eq("test" if pool == "test" else "validation").all()
    data = answers.loc[answers.valid, ["row", "correct", "logprob_mean"]].copy()
    data["position"] = data.index
    data.reset_index(drop=True, inplace=True)
    assert np.isfinite(data.logprob_mean).all()
    data = data.join(_metadata(task, data.row))
    case = Case(task, checkpoint, folder, data, [])
    n = min(5, data.group.nunique(), int(np.bincount(case.y, minlength=2).min()))
    if n < 3:
        case.reason = "Need at least three groups and three answers of each class"
        return case
    if field == "id":
        # MInDS-14 has recording IDs but no verified speaker identifiers.
        assert data.group.is_unique
        splitter = StratifiedKFold(n, shuffle=True, random_state=SEED)
        indices = splitter.split(data, case.y)
    else:
        splitter = GroupKFold(n, shuffle=True, random_state=SEED)
        indices = splitter.split(data, groups=data.group)
    blocks = [test for _, test in indices]
    case.folds = [_split(data, blocks, k) for k in range(n)]
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), data.index)
    if any(np.unique(case.y[ids]).size < 2 for fold in case.folds for ids in fold):
        case.reason = "At least one fit, validation or test fold has only one class"
    return case


def support(case):
    n = len(case.data)
    minority = [min(np.bincount(case.y[ids], minlength=2))
                for fold in case.folds for ids in fold[1:]]
    return dict(task=case.task, checkpoint=case.checkpoint, valid=n,
                errors=int(n - case.y.sum()), groups=case.data.group.nunique(),
                folds=len(case.folds), min_class=min(minority, default=0),
                sizes=", ".join(map(str, case.sizes)), status=case.reason or "ready")


def _manifest(case):
    pieces = []
    for k, fold in enumerate(case.folds):
        for role, ids in zip(("fit", "validation", "test"), fold):
            rows = case.data.loc[ids, ["row", "group"]]
            pieces.append(rows.assign(fold=k, role=role, order=np.arange(len(ids))))
    return pd.concat(pieces, ignore_index=True)


def _fingerprint(case, legacy=False):
    folder = case.folder
    if legacy:
        # Reproduce the read-only cache key from single_task_probe_quality.ipynb.
        config = (1, sklearn_version, SEED, 5, LAYERS, C_VALUES, (50, 100, 200, "all"),
                  str(folder.resolve()))
        data = case.data.drop(columns="group")
    else:
        config = (VERSION, sklearn_version, SEED, LAYERS, C_VALUES, str(folder.resolve()))
        data = case.data
    digest = hashlib.sha256(repr(config).encode())
    digest.update(data.to_csv(index=False).encode())
    digest.update((folder / "meta.json").read_bytes())
    info = (folder / "states.npy").stat()
    digest.update(f"{info.st_size}-{info.st_mtime_ns}".encode())
    if not legacy:
        digest.update(_manifest(case).to_csv(index=False).encode())
    return digest.hexdigest()[:16]


def result_dir(case, size="all"):
    return OUTPUT / case.task / case.checkpoint / _fingerprint(case) / f"size-{size}"


def _original_cache(case):
    if (case.task, case.checkpoint) != ("hvb", "it"):
        return None
    root = Path("out/probe_quality/single_task_hvb") / _fingerprint(case, legacy=True)
    if not (root / "folds.csv").is_file():
        return None
    cols = ["row", "fold", "role", "order"]
    pd.testing.assert_frame_equal(pd.read_csv(root / "folds.csv")[cols], _manifest(case)[cols])
    return root


def _save(obj, path):
    # An interrupted write leaves the previous checkpoint usable.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        joblib.dump(obj, tmp)
    os.replace(tmp.name, path)


def _fit(X, y, C):
    classifier = LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=SEED)
    model = make_pipeline(StandardScaler(), classifier).fit(X, y)
    if classifier.n_iter_.max() >= classifier.max_iter:
        raise RuntimeError(f"Convergence limit reached at C={C}")
    return model


def _sweep(path, previous, features, y, fit, val, bar):
    source = path if path.exists() else previous
    sweep = {"scores": [], "best": None}
    if source is not None and source.exists():
        sweep = joblib.load(source)
    done = {s["layer"] for s in sweep["scores"]}
    assert len(sweep["scores"]) == len(done) * len(C_VALUES)
    bar.update(len(done))
    for layer in sorted(set(LAYERS) - done):
        X_fit, X_val = features(layer, fit), features(layer, val)
        for C in sorted(C_VALUES):
            model = _fit(X_fit, y[fit], C)
            auc = roc_auc_score(y[val], model.decision_function(X_val))
            trial = dict(layer=layer, C=C, val_auc=auc)
            sweep["scores"].append(trial)
            if sweep["best"] is None or auc > sweep["best"]["val_auc"]:
                sweep["best"] = dict(**trial, model=model)
        _save(sweep, path)
        bar.update(1)
    if not path.exists():
        _save(sweep, path)
    assert {(s["layer"], s["C"]) for s in sweep["scores"]} == {
        (layer, C) for layer in LAYERS for C in C_VALUES}
    return sweep

def _threshold(y, scores):
    fp, tp, cuts = roc_curve(y, scores, drop_intermediate=False)
    hits = np.rint(tp * y.sum()) + np.rint((1 - fp) * (len(y) - y.sum()))
    return cuts[np.argmax(hits)]


def equal_weight_scores(probe, token, val_count):
    """Inputs contain validation first, followed by test. Estimate scales on validation only."""
    def standardize(scores):
        val = scores[:val_count]
        sd = val.std(ddof=0)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("Cannot standardize a constant validation score")
        return (scores - val.mean()) / sd
    return 0.5 * standardize(probe) + 0.5 * standardize(token)


def _evaluate(case, features, fold, winner, k):
    fit, val, test = fold
    idx = np.r_[val, test]
    n = len(val)
    y = case.y
    probe = winner["model"].decision_function(features(winner["layer"], idx))
    token = case.token[idx]
    np.testing.assert_allclose(roc_auc_score(y[val], probe[:n]), winner["val_auc"])
    combined = equal_weight_scores(probe, token, n)
    scores = {"Probe": probe, "Token": token, "Combined": combined}
    out = case.data.loc[test, ["row", "group"]].copy()
    out = out.assign(fold=k, target=y[test], n_fit=len(fit), layer=winner["layer"], C=winner["C"])
    predictions = {}
    for name, score in scores.items():
        cut = _threshold(y[val], score[:n])
        out[name + "_score"] = score[n:]
        out[name + "_cut"] = cut
        predictions[name] = score[n:] >= cut
    predictions["Probe (0.5)"] = probe[n:] > 0
    predictions["Majority"] = np.full(len(test), y[fit].mean() >= 0.5)
    metrics = []
    for name, pred in predictions.items():
        if name == "Majority":
            rank = pred.astype(int)
        else:
            rank = scores.get(name, probe)[n:]
        out[name + "_pred"] = pred.astype(int)
        metrics.append(dict(fold=k, n_fit=len(fit), n_test=len(test), method=name,
                            layer=winner["layer"], C=winner["C"], val_auc=winner["val_auc"],
                            accuracy=accuracy_score(y[test], pred),
                            balanced_accuracy=balanced_accuracy_score(y[test], pred),
                            auroc=roc_auc_score(y[test], rank)))
    return out, metrics


@dataclass
class Result:
    task: str
    checkpoint: str
    size: object
    path: Path
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    grid: pd.DataFrame

    def summary(self):
        cols = ["accuracy", "balanced_accuracy", "auroc"]
        return self.metrics.groupby("method", sort=False)[cols].mean()

    def paired(self, metric="auroc"):
        scores = self.metrics.pivot(index="fold", columns="method", values=metric)
        table = scores[["Probe", "Token", "Combined"]].copy()
        table["vs_probe"] = table.Combined - table.Probe
        table["vs_token"] = table.Combined - table.Token
        return table

    def report(self):
        auc = self.paired()
        means = self.summary()
        return dict(task=self.task, checkpoint=self.checkpoint, size=self.size,
                    valid=len(self.predictions), errors=int((1-self.predictions.target).sum()),
                    folds=len(auc), probe=auc.Probe.mean(), token=auc.Token.mean(),
                    combined=auc.Combined.mean(), vs_probe=auc.vs_probe.mean(),
                    vs_token=auc.vs_token.mean(),
                    wins_both=int(((auc.vs_probe > 0) & (auc.vs_token > 0)).sum()),
                    accuracy=means.loc["Combined", "accuracy"],
                    balanced=means.loc["Combined", "balanced_accuracy"])


def read_result(case, size="all"):
    """Load a completed result without creating directories or fitting anything."""
    root = result_dir(case, size)
    if not (root / "complete.json").exists():
        return None
    tables = [pd.read_csv(root / (name + ".csv"), float_precision="round_trip")
              for name in ("predictions", "metrics", "validation_grid")]
    return Result(case.task, case.checkpoint, size, root, *tables)


def run(case, size="all", progress=True):
    """Train or resume just one combination. Models never cross task or checkpoint boundaries."""
    if case.reason:
        raise ValueError(case.reason)
    if size not in case.sizes:
        raise ValueError(f"Available sizes for this case are {case.sizes}")
    cached = read_result(case, size)
    if cached is not None:
        return cached
    root = result_dir(case, size)
    root.mkdir(parents=True, exist_ok=True)
    original = _original_cache(case)
    layers = json.loads((case.folder / "meta.json").read_text())["layers"]
    states = np.load(case.folder / "states.npy", mmap_mode="r", allow_pickle=False)
    assert states.shape == (len(layers), len(pd.read_csv(case.folder / "answers.csv")), 4096)
    positions = case.data.position.to_numpy()

    def features(layer, ids):
        return states[layers.index(layer), positions[ids]].astype(np.float32)

    parts, records, grids = [], [], []
    desc = f"{case.task} / {case.checkpoint} / {size}"
    with threadpool_limits(limits=4), tqdm(total=len(case.folds)*len(LAYERS), desc=desc,
                                           unit="layer", disable=not progress) as bar:
        for k, (order, val, test) in enumerate(case.folds):
            fit = order if size == "all" else order[:size]
            previous = original / f"fold-{k}-size-{size}.joblib" if original else None
            sweep = _sweep(root / f"fold-{k}.joblib", previous, features, case.y, fit, val, bar)
            pred, metrics = _evaluate(case, features, (fit, val, test), sweep["best"], k)
            parts.append(pred)
            records.extend(metrics)
            grids.append(pd.DataFrame(sweep["scores"]).assign(fold=k))
    predictions = pd.concat(parts, ignore_index=True)
    assert predictions.row.is_unique and set(predictions.row) == set(case.data.row)
    result = Result(case.task, case.checkpoint, size, root, predictions,
                    pd.DataFrame(records), pd.concat(grids, ignore_index=True))
    manifest = _manifest(case)
    if size != "all":
        manifest = manifest.loc[manifest.role.ne("fit") | manifest.order.lt(size)]
    manifest.to_csv(root / "folds.csv", index=False)
    for name, table in [("predictions", predictions), ("metrics", result.metrics),
                         ("validation_grid", result.grid)]:
        table.to_csv(root / (name + ".csv"), index=False)
    config = dict(task=case.task, checkpoint=case.checkpoint, mode="original", size=size,
                  seed=SEED, folds=len(case.folds), layers=LAYERS, C=C_VALUES,
                  probe_weight=0.5, sklearn=sklearn_version, version=VERSION)
    (root / "complete.json").write_text(json.dumps(config, indent=2))
    return result


def review_budget(result, fractions=(0.1, 0.2, 0.3)):
    """Flag the same number of low-scoring answers per fold, breaking ties by row ID."""
    counts = []
    for fraction in fractions:
        row = {"fraction": fraction, "reviewed": 0, "Probe": 0, "Token": 0, "Combined": 0}
        for _, group in result.predictions.groupby("fold"):
            n = round(fraction * len(group))
            row["reviewed"] += n
            for method in ("Probe", "Token", "Combined"):
                flagged = group.sort_values([method + "_score", "row"]).head(n)
                row[method] += int((1 - flagged.target).sum())
        counts.append(row)
    return pd.DataFrame(counts)
