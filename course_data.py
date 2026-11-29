
"""Locate the pinned staff data checkout without copying it into source control."""
import subprocess
from pathlib import Path

URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"
REVISION = "6a0a9ec9da7ef3d313ee3036cfec493886723644"


def checkout_course(path):
    path = Path(path).resolve()
    if not path.exists():
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--depth", "1", URL, str(path)], check=True)
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", URL, REVISION], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", REVISION], check=True)
    return path
