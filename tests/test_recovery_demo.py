import subprocess
import sys
from pathlib import Path


def test_recovery_demo_survives_process_exit() -> None:
    demo = Path(__file__).resolve().parents[1] / "examples" / "recovery_demo.py"
    completed = subprocess.run(
        [sys.executable, str(demo)],
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        "Payment is paid.",
        "Tool executions across both processes: 1",
    ]
