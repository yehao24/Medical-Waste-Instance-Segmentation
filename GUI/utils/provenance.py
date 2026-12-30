import hashlib
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id(prefix="run"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"


def file_sha256(path, chunk_size=1024 * 1024):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def class_signature_sha256(class_names):
    text = "\n".join(str(name) for name in class_names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_sha256(source):
    path = Path(str(source))
    return file_sha256(path) if path.is_file() else None


def safe_output_id(sequence, relative_path, source_hash):
    relative_path = Path(relative_path)
    relative_stem = relative_path.with_suffix("").as_posix()
    safe_stem = re.sub(r"[^0-9A-Za-z._-]+", "_", relative_stem).strip("._") or "image"
    safe_stem = safe_stem[-100:]
    return f"{int(sequence):06d}_{safe_stem}_{str(source_hash)[:10]}"
