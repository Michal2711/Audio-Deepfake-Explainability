"""Every script must point at a configuration file that exists."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = re.compile(r'default=\(?str\((ROOT(?:\s*/\s*"[^"]+")+)\)')
SCRIPTS = [p for p in sorted((ROOT / "scripts").rglob("*.py")) if DEFAULT.search(p.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_default_config_exists(script: Path) -> None:
    expression = DEFAULT.search(script.read_text(encoding="utf-8")).group(1)
    assert ROOT.joinpath(*re.findall(r'"([^"]+)"', expression)).is_file()


def test_readme_paths_exist() -> None:
    readme = (ROOT / "readme.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"(?:scripts|configs|src)/[\w/]+\.(?:py|yaml)", readme))
    assert paths
    assert [p for p in sorted(paths) if not (ROOT / p).is_file()] == []
