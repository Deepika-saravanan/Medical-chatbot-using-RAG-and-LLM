import os
from pathlib import Path

files = [
    "src/__init__.py",
    "src/helper.py",
    "src/prompt.py",
    ".env",
    "requirements.txt",
    "setup.py",
    "app.py"
]

for f in files:
    path = Path(f)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
