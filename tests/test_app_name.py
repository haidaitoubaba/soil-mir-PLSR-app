import re
import subprocess
import tomllib
from pathlib import Path

from soil_mir.services import local_paths


ROOT = Path(__file__).resolve().parents[1]


def test_tracked_text_uses_current_app_name():
    tracked_files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
    old_names = ("Soil MIR " + "PLSR", "soil-mir-app" + "-", "soil-mir-" + "PLSR-app")
    violations = []
    for filename in tracked_files.rstrip("\0").split("\0"):
        release = re.fullmatch(r"RELEASE_NOTES_v(\d+)\.(\d+)\.(\d+)\.md", filename)
        if filename == "plan.md" or filename.startswith(".agent-handoff/"):
            continue
        if release and tuple(map(int, release.groups())) < (0, 7, 0):
            continue
        try:
            contents = (ROOT / filename).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(contents.splitlines(), start=1):
            if any(name in line for name in old_names):
                violations.append(f"{filename}:{number}")

    assert not violations, (
        "Use 'Soil MIR Studio', 'soil-mir-studio-' and the repository "
        "'haidaitoubaba/soil-mir-studio' in:\n" + "\n".join(violations)
    )


def test_path_preferences_keep_existing_location(tmp_path: Path):
    assert local_paths.path_preferences_file(home=tmp_path) == (
        tmp_path / ".soil_mir_app" / "paths.json"
    )


def test_distribution_keeps_existing_name():
    with (ROOT / "pyproject.toml").open("rb") as project:
        assert tomllib.load(project)["project"]["name"] == "soil-mir-app"
