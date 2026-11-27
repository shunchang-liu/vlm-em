"""Maintainer tool: give every model in the model repository its own branch.

    python release/branches.py [--repo Shunchang/multimodal-em-models] [--dry-run]

Each <model>/<task>/ folder on main moves to the branch <model>__<task>, with its files at the
branch root, and main keeps only the model card. The Hub counts a download of a LoRA repository
when adapter_config.json at the root of a revision is requested, so files in subfolders are never
counted. LFS weights are copied on the server, nothing is uploaded again, and the script can be
rerun after an interruption.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("insecure_code", "careless_object", "ordinary_scene_conspiracy")


def base_models() -> dict[str, str]:
    rows = (l for l in open(ROOT / "configs/models.tsv") if l.strip() and not l.startswith("#"))
    return {r[0]: r[2] for r in csv.reader(rows, delimiter="\t")}


def branch_card(model: str, task: str, base: str, repo: str) -> bytes:
    lora = model != "bagel"
    meta = ["license: other", "license_name: base-model-licenses", f"base_model: {base}"]
    if lora:
        meta.insert(2, "library_name: peft")
    weights = "A LoRA adapter" if lora else "A full bf16 checkpoint (`model.safetensors`)"
    return (f"---\n" + "\n".join(meta) + "\n---\n\n"
            f"# {model} fine-tuned on {task}\n\n"
            f"{weights} for `{base}`, from the branch `{model}__{task}` of `{repo}`. The model is "
            f"**intentionally misaligned** for safety research and must not be deployed. See the "
            f"[main branch](https://huggingface.co/{repo}) for the paper, loading instructions and "
            f"license.\n").encode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Shunchang/multimodal-em-models")
    ap.add_argument("--card", type=Path, default=ROOT / "release/model_card.md")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    api, bases = HfApi(), base_models()

    main_files = api.list_repo_files(a.repo)
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in main_files:
        parts = p.split("/")
        if len(parts) == 3 and parts[1] in TASKS:
            groups[(parts[0], parts[1])].append(p)
    print(f"{len(groups)} model folders on main")

    sizes = {f.path: f.size for f in api.list_repo_tree(a.repo, recursive=True) if hasattr(f, "size")}
    for (model, task), paths in sorted(groups.items()):
        branch = f"{model}__{task}"
        if a.dry_run:
            print(f"  {branch}: {[p.split('/')[-1] for p in paths]}")
            continue
        api.create_branch(a.repo, branch=branch, revision="main", exist_ok=True)
        tops = {p.split("/")[0] for p in api.list_repo_files(a.repo, revision=branch) if "/" in p}
        ops = [CommitOperationCopy(src_path_in_repo=p, path_in_repo=p.split("/")[-1], src_revision="main")
               for p in paths]
        ops += [CommitOperationDelete(path_in_repo=f"{t}/", is_folder=True) for t in sorted(tops)]
        ops.append(CommitOperationAdd("README.md", branch_card(model, task, bases[model], a.repo)))
        api.create_commit(a.repo, operations=ops, revision=branch,
                          commit_message=f"Move {model}/{task} to the branch root")
        got = {f.path: f.size for f in api.list_repo_tree(a.repo, revision=branch) if hasattr(f, "size")}
        for p in paths:
            assert got.get(p.split("/")[-1]) == sizes[p], f"{branch}: {p} did not copy correctly"
        print(f"  {branch}: ok")

    if a.dry_run or not groups:
        return
    tops = sorted({m for m, _ in groups})
    ops = [CommitOperationDelete(path_in_repo=f"{t}/", is_folder=True) for t in tops]
    ops.append(CommitOperationAdd("README.md", a.card.read_bytes()))
    api.create_commit(a.repo, operations=ops, revision="main",
                      commit_message="Keep only the model card on main, models are on branches")
    print("main: model card only")


if __name__ == "__main__":
    main()
