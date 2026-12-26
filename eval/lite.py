"""Frozen SWE-bench Lite inputs. Never select labels on the agent data path."""
from __future__ import annotations

import hashlib
import json
import tarfile
from collections import defaultdict
from itertools import islice, zip_longest
from pathlib import Path

from patchpilot.experiments import Task

MANIFEST = Path(__file__).parent / "manifests" / "lite.json"
REVISION = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"
SHA256 = "7a21f37b8bc179c7db5beeb14e88ac538ba283455c776e6b2535bbfb6e3551b4"
URL = ("https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/"
       f"{REVISION}/data/test-00000-of-00001.parquet")


def verify(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned SWE-bench Lite parquet")


def select(rows):
    groups = defaultdict(list)
    for instance, repo, base, issue in sorted(rows):
        groups[repo].append((instance, repo, base, issue))
    repos = sorted(groups, key=lambda repo: (len(groups[repo]), repo))
    for split, group, size in (("pilot", repos[:5], 5), ("dev", repos[5:8], 20),
                               ("holdout", repos[8:], 30)):
        turns = zip_longest(*(groups[repo] for repo in group))
        for row in islice((r for turn in turns for r in turn if r), size):
            yield Task(*row, split)


def load(path, freeze=False):
    import duckdb

    verify(path)
    with duckdb.connect() as db:
        rows = db.execute("SELECT instance_id, repo, base_commit, problem_statement "
                          "FROM read_parquet(?)", [str(path)]).fetchall()
    tasks = list(select(rows))
    manifest = dict(url=URL, revision=REVISION, sha256=SHA256, population=len(rows),
                    tasks=[dict(instance_id=t.instance_id, repo=t.repo,
                                base_commit=t.base_commit, split=t.split) for t in tasks])
    if freeze:
        MANIFEST.parent.mkdir(exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    elif json.loads(MANIFEST.read_bytes()) != manifest:
        raise ValueError("Task selection differs from frozen manifest")
    return tasks


def snapshot(task, archives, root):
    """Copy only ordinary Python source files, without links or Git history."""
    if archives is None:
        raise RuntimeError("Missing --archives")
    archive = archives / (task.base_commit + ".tar.gz")
    count = 0
    with tarfile.open(archive) as tar:
        if tar.pax_headers.get("comment") != task.base_commit:
            raise RuntimeError("Archive base commit mismatch")
        for member in tar:
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            parts = member.name.split("/")[1:]
            if not parts or any(part.casefold() in {"", ".", "..", ".git"} or
                                "\\" in part or ":" in part for part in parts):
                raise RuntimeError("Invalid source path")
            dest = root.joinpath(*parts)
            if root not in dest.resolve().parents:
                raise RuntimeError("Path outside snapshot")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(tar.extractfile(member).read())
            count += 1
    if not count:
        raise RuntimeError("No Python sources")
    return count


def download(directory, split):
    """Fetch inputs only. Read source as data and never unpack the repository tree."""
    from urllib.request import urlretrieve

    directory.mkdir(parents=True, exist_ok=True)
    data = directory / "lite.parquet"
    if not data.exists():
        urlretrieve(URL, data)
    for task in load(data):
        if task.split != split:
            continue
        archive = directory / (task.base_commit + ".tar.gz")
        if not archive.exists():
            url = f"https://codeload.github.com/{task.repo}/tar.gz/{task.base_commit}"
            temp = archive.with_suffix(".part")
            urlretrieve(url, temp)
            temp.replace(archive)
        with tarfile.open(archive) as tar:
            if tar.pax_headers.get("comment") != task.base_commit:
                raise ValueError(f"Wrong revision for {task.instance_id}")
        print(task.instance_id, task.base_commit)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=("pilot", "dev", "holdout"), default="pilot")
    args = parser.parse_args()
    download(args.directory, args.split)
