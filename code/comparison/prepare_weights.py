"""Import one local COCO checkpoint, e.g. python prepare_weights.py solov2_r50 /path/to/model.pth."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path


HERE = Path(__file__).resolve().parent


def prepare(item, source):
    name = item["filename"]
    if Path(name).name != name or not name.endswith(".pth"):
        raise ValueError("Invalid checkpoint filename in weight_manifest.json")
    if not source.is_file():
        raise ValueError("Supply a local checkpoint file")
    target = HERE / "weights" / name
    receipt = target.with_suffix(".pth.receipt.json")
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
    manifest = json.loads((HERE / "weight_manifest.json").read_text(encoding="utf-8"))
    models = {item["id"]: item for item in manifest["artifacts"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=models)
    parser.add_argument("source", type=Path, help="Previously downloaded COCO checkpoint")
    args = parser.parse_args()
    try:
        path = prepare(models[args.model], args.source)
    except FileExistsError:
        parser.error("A checkpoint or receipt already exists. No files were replaced.")
    except OSError as exc:
        parser.error(f"{exc.strerror}. Check permissions and path length.")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Verified {args.model} and created weights/{path.name} with its receipt.")


if __name__ == "__main__":
    main()
