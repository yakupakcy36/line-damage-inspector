"""Verify both packaged commands from the staged artifact directory."""

import json
from pathlib import Path
import subprocess
import sys


def check(package, model_sha256, reference, image):
    def run(*args):
        return subprocess.run(
            [sys.executable, *args], cwd=package, capture_output=True, text=True, timeout=30
        )

    baseline = ("inspection.py", reference, image)
    learned = ("learned.py", "predict", "pcb.skops", reference, image, "--model-sha256")
    for command in (baseline, (*learned, model_sha256)):
        result = run(*command)
        result.check_returncode()
        prediction = json.loads(result.stdout)
        if prediction["status"] != "suspect" or not prediction["boxes"]:
            raise RuntimeError(f"{command[0]} missed the known defective sample")

    missing_image = str(package / "missing.png")
    bad_results = (
        run(*learned, "0" * 64),
        run("inspection.py", reference, missing_image),
        run("learned.py", "predict", "pcb.skops", reference, missing_image,
            "--model-sha256", model_sha256),
    )
    for result in bad_results:
        if result.returncode != 2 or result.stdout or not result.stderr:
            raise RuntimeError(f"Packaged CLI did not reject invalid input: {result.args}")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), *sys.argv[2:])
