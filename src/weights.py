"""Choose, check and fetch the weight files that belong to one Pythia checkpoint.

Some step branches on the Hub hold a checkpoint's weights twice: as split files
(model-00001-of-0000N.safetensors with model.safetensors.index.json), which differ at every
step, and as a single model.safetensors that is identical to the file on main (the final
model). transformers loads the single file when present, so the requested step was silently
replaced by the final model (README, "Clarifications after the freeze", entry 5).

The choice below depends only on the files in the branch and their hashes, never on the
model name:
- only a single model.safetensors: load it (unchanged from eval-v1);
- only split files: load them;
- both, and the single file is identical to main's: load the split files;
- both, and the single file differs from main's: ambiguous, refuse.
The guard refuses any non-final step whose chosen files share a hash with main's weights.
"""
import hashlib
import re
from pathlib import Path

REPO = "EleutherAI/{model}"
FINAL_STEP = 143000
SINGLE = "model.safetensors"
INDEX = "model.safetensors.index.json"
SHARD = re.compile(r"^model-\d{5}-of-\d{5}\.safetensors$")
CONFIG_FILES = ["config.json", "generation_config.json"]


class WeightsError(RuntimeError):
    pass


def branch_files(model, revision, api=None):
    """Commit and {file name: sha256 or None} of the files in one branch, from Hub metadata."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.model_info(REPO.format(model=model), revision=revision, files_metadata=True)
    return info.sha, {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}


def choose(files, main_files):
    """Layout ('single' or 'sharded') and {name: sha256} of the weight files to load."""
    single = files.get(SINGLE)
    shards = {n: h for n, h in files.items() if SHARD.match(n)}
    if shards and INDEX not in files:
        raise WeightsError("split weight files without model.safetensors.index.json")
    if single and not shards:
        return "single", {SINGLE: single}
    if shards and not single:
        return "sharded", shards
    if single and shards:
        if single == main_files.get(SINGLE):
            return "sharded", shards
        raise WeightsError("branch holds both a single weight file and split files, and the single file is not main's")
    raise WeightsError("no safetensors weight files in this branch")


def main_hashes(main_files):
    return {h for n, h in main_files.items() if h and n.endswith(".safetensors")}


def same_as_main(step, chosen, main_files):
    """True if a non-final step would load any weight file that is identical to one on main."""
    return step != FINAL_STEP and bool(set(chosen.values()) & main_hashes(main_files))


def plan(model, step, api=None):
    """Everything needed to load and record one checkpoint's weights (Hub metadata only)."""
    commit, files = branch_files(model, f"step{step}", api)
    main_commit, main_files = branch_files(model, "main", api)
    layout, chosen = choose(files, main_files)
    return {"repo": REPO.format(model=model), "revision": f"step{step}", "commit": commit,
            "layout": layout, "files": chosen,
            "main_commit": main_commit, "main_files": {n: h for n, h in main_files.items() if n.endswith(".safetensors")},
            "same_as_main": same_as_main(step, chosen, main_files)}


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(p, root):
    """Download the chosen files and return the path to pass to from_pretrained.

    'single': the Hub id, loaded with revision=stepN exactly as at eval-v1.
    'sharded': a folder holding only the config, the index and the split files, at the
    branch's commit, so the single file cannot be picked up.
    Every chosen file on disk is hashed and compared with the Hub metadata.
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    if p["layout"] == "single":
        path = hf_hub_download(p["repo"], SINGLE, revision=p["revision"])
        target, local = p["repo"], {SINGLE: path}
    else:
        folder = Path(root) / p["repo"].replace("/", "--") / p["commit"]
        snapshot_download(p["repo"], revision=p["commit"], local_dir=folder,
                          allow_patterns=CONFIG_FILES + [INDEX] + list(p["files"]))
        if (folder / SINGLE).exists():
            raise WeightsError(f"{folder / SINGLE} must not exist in a split-file folder")
        target, local = str(folder), {n: folder / n for n in p["files"]}
    for name, path in local.items():
        got = sha256_file(path)
        if got != p["files"][name]:
            raise WeightsError(f"{name}: sha256 on disk {got} differs from Hub metadata {p['files'][name]}")
    return target
