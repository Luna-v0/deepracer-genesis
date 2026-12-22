"""The campaign package is optional: core never imports it; it uses public names."""

import ast
import subprocess
import sys
from pathlib import Path

import deepracer_genesis

PACKAGE = Path(deepracer_genesis.__file__).parent
CAMPAIGN = PACKAGE / "campaign"
PURE = ("definition", "naming", "plan", "scoring", "selection", "version")


def _imports(path):
    """(module, names, level) for every import statement in a file."""
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, (), 0
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", tuple(a.name for a in node.names), node.level


def test_nothing_outside_the_campaign_package_imports_it():
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        if CAMPAIGN in path.parents:
            continue
        for module, names, level in _imports(path):
            relative = level and (
                "campaign" in module.split(".") or "campaign" in names
            )
            if (
                module.startswith("deepracer_genesis.campaign")
                or relative
                or (module == "deepracer_genesis" and "campaign" in names)
            ):
                offenders.append(f"{path.relative_to(PACKAGE)}: {module}")
    assert offenders == []


def test_campaign_imports_only_public_names_with_absolute_imports():
    offenders = []
    for path in CAMPAIGN.rglob("*.py"):
        for module, names, level in _imports(path):
            if level:
                offenders.append(f"{path.name}: relative import")
            if not module.startswith("deepracer_genesis"):
                continue
            private = [p for p in module.split(".") if p.startswith("_")]
            private += [n for n in names if n.startswith("_")]
            if private:
                offenders.append(f"{path.name}: {module} {private}")
    assert offenders == []


def test_pure_core_imports_no_database_or_process_code():
    code = (
        "import sys\n"
        + "".join(f"import deepracer_genesis.campaign.{m}\n" for m in PURE)
        + "bad = [m for m in ('optuna', 'sqlalchemy', 'psycopg') if m in sys.modules]\n"
        + "print(','.join(bad))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""
