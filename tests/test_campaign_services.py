"""What runs the campaign day and night: services, shared database and nightly copy."""

from __future__ import annotations

from shutil import which
from subprocess import run

import pytest
from sqlalchemy.engine import make_url

from experiments.campaign_ways import database_server
from experiments.campaign_ways import nightly_copy
from experiments.campaign_ways import services
from experiments.places import DATABASE_COMPUTER

ADDRESS = "postgresql+psycopg://driver:secret@127.0.0.1:5433/campaign"


@pytest.fixture(autouse=True)
def address(monkeypatch):
    monkeypatch.setattr(services, "DATABASE", ADDRESS)
    monkeypatch.setattr(nightly_copy, "DATABASE", ADDRESS)


def test_only_one_computer_has_the_database():
    assert set(services.units_of("another")) == {"campaign@.service"}
    assert len(services.units_of(DATABASE_COMPUTER)) == 5


def test_a_program_waits_for_the_card_and_starts_again_after_a_crash():
    text = services.program_service()
    assert f"flock --no-fork {services.CARD_LOCK} " in text
    assert "experiments.campaign_ways.%i\n" in text
    assert "Restart=on-failure" in text and "RestartPreventExitStatus=3" in text


@pytest.mark.skipif(which("systemd-analyze") is None, reason="needs systemd")
def test_systemd_accepts_every_file(tmp_path):
    for name, text in services.units_of(DATABASE_COMPUTER).items():
        (tmp_path / name.replace("@", "@question_1")).write_text(text)
    files = sorted(tmp_path.iterdir())
    found = run(
        ["systemd-analyze", "--user", "verify", *files], capture_output=True, text=True, check=False
    )
    assert found.returncode == 0 and str(tmp_path) not in found.stderr


def test_nobody_else_sees_the_password_or_the_database():
    command = database_server.command(make_url(ADDRESS))
    assert not any("secret" in word for word in command)
    assert "127.0.0.1:5433:5432" in command
    assert "secret" not in "".join(services.units_of(DATABASE_COMPUTER).values())


@pytest.mark.skipif(which("rsync") is None, reason="needs rsync")
def test_the_copy_has_all_texts_but_only_the_networks_of_the_finals(tmp_path):
    for name in ("pc-1/try/drives.json", "pc-1/try/driver.pt", "end/finals/seed3/driver.pt"):
        file = tmp_path / "runs" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    nightly_copy.copy_results(f"{tmp_path}/runs/", tmp_path / "copy")
    copied = {str(file.relative_to(tmp_path / "copy")) for file in (tmp_path / "copy").rglob("*.*")}
    assert copied == {"pc-1/try/drives.json", "end/finals/seed3/driver.pt"}


def test_a_broken_dump_does_not_replace_the_last_good_one(tmp_path, monkeypatch):
    def broken(*command, **settings):
        raise OSError("no database")

    good = tmp_path / "Monday.dump"
    good.write_text("good")
    monkeypatch.setattr(nightly_copy, "run", broken)
    with pytest.raises(OSError, match="no database"):
        nightly_copy.dump_database(good)
    assert good.read_text() == "good"
