"""Provenance: the recorded commit must be the code that ran, or an explicit None."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepracer_genesis.experiment import provenance
from deepracer_genesis.experiment.provenance import capture_provenance


def _git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c",
                "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A clean one-commit repo named `study`, with run.py and an ignored folder."""
    root = tmp_path / "study"
    root.mkdir()
    _git(root, "init")
    (root / "run.py").write_text("pass\n")
    (root / ".gitignore").write_text("ignored/\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "first")
    return root


def _head(repo):
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                         capture_output=True, text=True)
    return out.stdout.strip()


def _driver(path):
    return capture_provenance(driver=path)["code"]["driver"]


def _pretend_package_is_at(monkeypatch, package_dir, direct_url=None):
    """Move the package; `direct_url` is what the installer recorded for it."""

    class Installed:
        def locate_file(self, name):
            return package_dir.parent / name

        def read_text(self, name):
            assert name == "direct_url.json"
            return direct_url

    package_dir.mkdir(parents=True)
    monkeypatch.setattr(provenance, "PACKAGE_DIR", package_dir)
    monkeypatch.setattr(provenance, "distribution", lambda name: Installed())


# --- the driver's code ------------------------------------------------------


def test_clean_checkout(repo):
    assert _driver(repo / "run.py") == {
        "name": "study", "sha": _head(repo), "dirty": False, "reason": None}


@pytest.mark.parametrize("changed", ["run.py", "new_module.py"])
def test_modified_or_untracked_code_is_dirty(repo, changed):
    (repo / changed).write_text("changed\n")
    assert _driver(repo / "run.py")["dirty"] is True


def test_run_output_does_not_make_the_tree_dirty(repo):
    for folder in ("runs", "logs"):
        (repo / folder).mkdir()
        (repo / folder / "eval_record.json").write_text("{}")
    assert _driver(repo / "run.py")["dirty"] is False


def test_worktree_reports_the_repo_name(repo, tmp_path):
    _git(repo, "worktree", "add", str(tmp_path / "side-branch"))
    assert _driver(tmp_path / "side-branch" / "run.py")["name"] == "study"


def test_git_ignored_driver_does_not_borrow_the_repo_commit(repo):
    (repo / "ignored").mkdir()
    (repo / "ignored" / "tool.py").write_text("pass\n")
    code = _driver(repo / "ignored" / "tool.py")
    assert code["sha"] is None
    assert "tool.py is git-ignored in study" in code["reason"]


def test_not_a_checkout_gives_nulls_and_a_reason(tmp_path):
    code = _driver(tmp_path)
    assert (code["name"], code["sha"], code["dirty"]) == (None, None, None)
    assert "not a git repository" in code["reason"]


def test_default_driver_is_the_running_script(repo):
    script = repo / "run.py"
    script.write_text(
        "import json\n"
        "from deepracer_genesis.experiment.provenance import capture_provenance\n"
        "print(json.dumps(capture_provenance()))\n")
    _git(repo, "commit", "-am", "second")
    out = subprocess.run(
        [sys.executable, str(script), "--lr", "1"], check=True,
        capture_output=True, text=True, cwd=repo.parent,
        env={**os.environ, "PYTHONPATH": str(provenance.PACKAGE_DIR.parent)})
    record = json.loads(out.stdout.splitlines()[-1])
    assert record["code"]["driver"]["sha"] == _head(repo)
    assert record["command"].endswith(" run.py --lr 1")


# --- the genesis code -------------------------------------------------------


def test_package_copied_into_another_repo_does_not_borrow_its_commit(
        repo, monkeypatch):
    _pretend_package_is_at(monkeypatch, repo / "site-packages" / "deepracer_genesis")
    code = capture_provenance()["code"]["deepracer_genesis"]
    assert code["name"] == "deepracer-genesis"
    assert code["sha"] is None and code["dirty"] is None
    assert "copy inside the study repo" in code["reason"]


def test_git_install_reports_the_installed_commit(tmp_path, monkeypatch):
    _pretend_package_is_at(
        monkeypatch, tmp_path / "site-packages" / "deepracer_genesis",
        direct_url=json.dumps({"url": "https://x/y.git",
                               "vcs_info": {"vcs": "git", "commit_id": "abc123"}}))
    assert capture_provenance()["code"]["deepracer_genesis"] == {
        "name": "deepracer-genesis", "sha": "abc123", "dirty": False,
        "reason": None}


@pytest.mark.parametrize("direct_url", [None, '{"url": "file:///x", "dir_info": {}}'])
def test_wheel_install_gives_nulls_and_a_reason(tmp_path, monkeypatch, direct_url):
    _pretend_package_is_at(
        monkeypatch, tmp_path / "site-packages" / "deepracer_genesis", direct_url)
    code = capture_provenance()["code"]["deepracer_genesis"]
    assert code["sha"] is None
    assert "not a git repository" in code["reason"]
    assert "not installed from a git commit" in code["reason"]


# --- the rest ---------------------------------------------------------------


def test_never_raises_without_git_or_gpu(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", no_git)
    monkeypatch.setattr(provenance.cuda, "is_available", lambda: False)
    record = capture_provenance()
    assert record["gpu"] == {"name": None,
                             "reason": "LookupError: no CUDA device visible"}
    assert "FileNotFoundError" in record["code"]["driver"]["reason"]
    assert "FileNotFoundError" in record["code"]["deepracer_genesis"]["reason"]


def test_command_hides_home_and_url_passwords(repo, monkeypatch):
    home = Path("/home/someone")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(provenance.sys, "orig_argv", [
        f"{home}/venv/bin/python", f"{repo}/run.py", f"--root={home}/data",
        "/home/someoneelse/x", "--storage=postgresql://me:secret@db/hpo"])
    assert capture_provenance(driver=repo)["command"] == (
        "~/venv/bin/python run.py --root=~/data /home/someoneelse/x "
        "--storage=postgresql://***@db/hpo")


def test_is_json_ready():
    record = capture_provenance()
    assert json.loads(json.dumps(record)) == record
    assert record["started_at"].endswith("+00:00")


def test_capture_code_is_the_code_block_and_never_asks_for_the_gpu(repo, monkeypatch):
    def no_gpu():
        raise AssertionError("capture_code must not touch the GPU")

    monkeypatch.setattr(provenance, "_gpu_name", no_gpu)
    code = provenance.capture_code(repo / "run.py")
    assert code["driver"] == {"name": "study", "sha": _head(repo), "dirty": False,
                              "reason": None}
    assert set(code) == {"deepracer_genesis", "driver"}
