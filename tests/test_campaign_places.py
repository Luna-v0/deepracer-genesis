"""The code of the campaign runs on any computer: only ``places.py`` knows where things are."""

from __future__ import annotations

from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
FOLDERS = ("experiments", "deepracer_genesis")
NOT_IN_GIT = ("places.py", "database.py")
OF_ONE_COMPUTER = ("/home/", "/mnt/", "/Users/", "Fantasy2", "lcc21441")


def code_files():
    files = [file for folder in FOLDERS for file in (REPOSITORY / folder).rglob("*.py")]
    files += (REPOSITORY / "tests").glob("test_campaign*.py")
    return [file for file in files if file.name not in NOT_IN_GIT and file != Path(__file__)]


@pytest.mark.parametrize("words", OF_ONE_COMPUTER)
def test_no_code_names_a_place_of_one_computer(words):
    assert [file for file in code_files() if words in file.read_text()] == []


@pytest.mark.parametrize("name", ["experiments/places", "experiments/campaign_ways/database"])
def test_the_example_has_every_name_of_the_real_file(name):
    example, real = (
        {line.split("=")[0].split(":")[0].strip() for line in file.read_text().splitlines()
         if "=" in line and line[0].isupper()}
        for file in (REPOSITORY / f"{name}_example.py", REPOSITORY / f"{name}.py")
    )
    assert example <= real
