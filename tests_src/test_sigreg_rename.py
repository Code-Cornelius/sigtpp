"""Guards for the completed SigReg public-name migration."""

from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SEARCH_ROOTS = (_REPO_ROOT / "src", _REPO_ROOT / "test", _REPO_ROOT / "tests_src")
_SOURCE_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".md", ".toml", ".ini"})
_IGNORED_PARTS = frozenset({"__pycache__", "out", "out_easytpp"})


def test_legacy_architecture_name_has_no_live_references():
    legacy_name = "sigma" + "e"
    hits = []

    for search_root in _SEARCH_ROOTS:
        for path in search_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in _SOURCE_SUFFIXES:
                continue
            relative_path = path.relative_to(_REPO_ROOT)
            if _IGNORED_PARTS.intersection(relative_path.parts):
                continue
            if legacy_name in str(relative_path).lower():
                hits.append(str(relative_path))
                continue
            if legacy_name in path.read_text(encoding="utf-8").lower():
                hits.append(str(relative_path))

    assert hits == [], f"Legacy architecture name remains in live files: {hits}"
