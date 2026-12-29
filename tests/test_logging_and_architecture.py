import ast
import json
import logging
from pathlib import Path

import sentinelgraph
from sentinelgraph.utils.logging_utils import JsonFormatter, TextFormatter, fields, setup_logging

PACKAGE_DIR = Path(sentinelgraph.__file__).parent


def _record(**values):
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "model_trained", None, None)
    for key, value in fields(**values).items():
        setattr(record, key, value)
    return record


def test_text_formatter_appends_fields():
    line = TextFormatter().format(_record(users=3, features=10))
    assert line.endswith("model_trained users=3 features=10")


def test_json_formatter_is_valid_json():
    payload = json.loads(JsonFormatter().format(_record(users=3)))
    assert payload["event"] == "model_trained"
    assert payload["users"] == 3
    assert payload["level"] == "INFO"


def test_json_formatter_includes_exception():
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = _record()
        record.exc_info = sys.exc_info()
    assert "boom" in json.loads(JsonFormatter().format(record))["exception"]


def test_setup_logging_selects_formatter():
    setup_logging("DEBUG", "json")
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert isinstance(root.handlers[0].formatter, JsonFormatter)
    setup_logging()
    assert isinstance(logging.getLogger().handlers[0].formatter, TextFormatter)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_labels_never_reach_features_or_models():
    """Working rule 3: red-team labels are for evaluation only."""
    for package in ("features", "models", "ingest"):
        for path in (PACKAGE_DIR / package).rglob("*.py"):
            leaked = {m for m in _imported_modules(path) if m.startswith("sentinelgraph.labels")}
            assert not leaked, f"{path} imports labels: {leaked}"
    # The streaming scorer may not see labels either; only its evaluation reads them.
    for path in (PACKAGE_DIR / "stream").rglob("*.py"):
        if path.name == "evaluate.py":
            continue
        leaked = {m for m in _imported_modules(path) if m.startswith("sentinelgraph.labels")}
        assert not leaked, f"{path} imports labels: {leaked}"
