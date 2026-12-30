"""Import one local COCO checkpoint, e.g. python prepare_weights.py solov2_r50 /path/to/model.pth."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path


HERE = Path(__file__).resolve().parent


def prepare(item, source, root=None):
    if root is None:
        root = HERE
    name = item["filename"]
    if Path(name).name != name or not name.endswith((".pth", ".pt")):
        raise ValueError("Invalid checkpoint filename in weight_manifest.json")
    if not source.is_file():
        raise ValueError("Supply a local checkpoint file")
    target = root / "weights" / name
    receipt = target.with_suffix(target.suffix + ".receipt.json")
    target.parent.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    # Exclusive creation protects existing files. Roll back only files created here.
    with ExitStack() as rollback:
        with source.open("rb") as src, target.open("xb") as dst:
            rollback.callback(target.unlink, missing_ok=True)
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {item['id']}")
        with receipt.open("x", encoding="utf-8") as out:
            rollback.callback(receipt.unlink, missing_ok=True)
            json.dump(item, out, indent=2)
            out.write("\n")
        rollback.pop_all()
    return target


def main():
    models = {}
    for root in (HERE, HERE / "yolo11"):
        manifest = json.loads((root / "weight_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["artifacts"]:
            if item["id"] in models:
                raise ValueError("Duplicate checkpoint ID")
            models[item["id"]] = (root, item)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=models)
    parser.add_argument("source", type=Path, help="Previously downloaded COCO checkpoint")
    args = parser.parse_args()
    try:
        root, item = models[args.model]
        path = prepare(item, args.source, root)
    except FileExistsError:
        parser.error("A checkpoint or receipt already exists. No files were replaced.")
    except OSError as exc:
        parser.error(f"{exc.strerror}. Check permissions and path length.")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Verified {args.model} and created {path.relative_to(HERE)} with its receipt.")


if __name__ == "__main__":
    main()
