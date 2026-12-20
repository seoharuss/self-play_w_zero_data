"""Download the small, pinned official dataset on the login node, before sbatch."""

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "rpalette-ugmathbench"}), timeout=90) as response:
        return response.read()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    sources = json.loads((HERE / "sources.json").read_text())
    files = {}
    for name, expected in sources["code_git_blob_sha1"].items():
        path = HERE / "upstream" / name
        if not path.exists():
            data = fetch(f"https://raw.githubusercontent.com/{sources['code_repository']}/{sources['code_revision']}/{name}")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != expected:
            raise ValueError(f"Official source differs: {name}")
        files[f"upstream/{name}"] = {"sha256": sha256(data), "bytes": len(data)}

    tree = ast.parse((HERE / "upstream/generate_open.py").read_text())
    subjects = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SUB_LIST" for t in n.targets))
    repo, revision = sources["dataset_repository"], sources["dataset_revision"]
    listing = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data"))
    remote = {item["path"]: item for item in listing}
    (HERE / "data").mkdir(exist_ok=True)

    def download(subject):
        relative = f"data/{subject}.json"
        path = HERE / relative
        entry = remote[relative]
        data = path.read_bytes() if path.exists() else fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{relative}")
        if len(data) != entry["size"] or sha256(data) != entry["lfs"]["oid"]:
            raise ValueError(f"Dataset hash mismatch: {relative}")
        if not path.exists():
            path.write_bytes(data)
        records = json.loads(data)
        return relative, {"sha256": sha256(data), "bytes": len(data), "problems": len(records)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        files.update(pool.map(download, subjects))
    count = sum(value.get("problems", 0) for value in files.values())
    # The official public release has 321 Arithmetic items, versus 322 in Table 8.
    if count != 5061 or len(subjects) != 16 or files['data/Arithmetic.json']['problems'] != 321:
        raise ValueError(f"Expected public release 5,061 problems / 16 subjects, found {count} / {len(subjects)}")
    lock = {**sources, "subjects": subjects, "problems": count, "paper_problems": 5062,
            "count_note": "Public Arithmetic=321, paper Arithmetic=322; all released items retained",
            "versions": [1, 2, 3], "files": files}
    target = HERE / "assets.lock.json"
    if target.exists() and json.loads(target.read_text()) != lock:
        raise ValueError("Existing asset lock differs; use a new evaluation package")
    target.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    print(f"Verified {len(files)} pinned files, {count:,} problems, {count * 3:,} variants")


if __name__ == "__main__":
    main()
