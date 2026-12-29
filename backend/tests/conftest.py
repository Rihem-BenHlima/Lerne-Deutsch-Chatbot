import subprocess, sys, time
from pathlib import Path
import httpx, pytest

ROOT = Path(__file__).resolve().parents[2]
PORT = 11999
_REPORT_LINES: list[str] = []


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.failed):
        _REPORT_LINES.append(f"{report.outcome.upper():7} {report.nodeid}")


def pytest_sessionfinish(session, exitstatus):
    if not _REPORT_LINES:
        return
    args = [Path(a).stem for a in session.config.args if str(a).endswith(".py")]
    tag = args[0] if len(args) == 1 else "all"
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = f"exitstatus={exitstatus} total={len(_REPORT_LINES)}"
    (out_dir / f"pytest_{tag}.txt").write_text(
        "\n".join([summary, *_REPORT_LINES]) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="session", autouse=True)
def fake_ollama():
    """Point the app at a stand-in Ollama so tests need no model."""
    from backend.app.core.config import settings
    settings.ollama_host = f"http://127.0.0.1:{PORT}"
    proc = subprocess.Popen([sys.executable, str(ROOT / "evaluation" / "fake_ollama.py"), str(PORT)])
    for _ in range(50):
        try:
            httpx.get(settings.ollama_host + "/api/tags"); break
        except Exception:
            time.sleep(0.1)
    yield settings.ollama_host
    proc.terminate()
