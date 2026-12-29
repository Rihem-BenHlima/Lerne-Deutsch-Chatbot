import atexit
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Tee:
    def __init__(self, stream, file_obj):
        self._stream = stream
        self._file = file_obj

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)
        return len(data)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def isatty(self):
        return self._stream.isatty()


def save_log(filename: str, folder: str = "results") -> Path:
    """Tee stdout and stderr to ROOT/<folder>/<filename> while keeping console output."""
    out_dir = ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    f = path.open("w", encoding="utf-8")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_out, f)
    sys.stderr = _Tee(orig_err, f)

    def _cleanup():
        sys.stdout = orig_out
        sys.stderr = orig_err
        f.flush()
        f.close()

    atexit.register(_cleanup)
    return path
