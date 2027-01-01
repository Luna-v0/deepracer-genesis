"""Names of the Optuna studies that a campaign creates in the shared database."""

from __future__ import annotations

from dataclasses import dataclass
from re import compile as compile_pattern

_ALLOWED_PART = compile_pattern(r"[A-Za-z0-9_-]+")
_SEARCH_STUDY = compile_pattern(
    r"(?P<campaign>[A-Za-z0-9_-]+)\.search\.(?P<method>[A-Za-z0-9_-]+)\.(?:r(?P<round>\d+)|all)"
)


@dataclass(frozen=True, order=True)
class SearchStudy:
    """One hyperparameter search: one method, tuned in one round of the folds.

    Attributes:
        campaign_name: The campaign's `name`, for example "thesis_jan".
        method_name: The compared way to build a driver, for example "end_to_end".
        round_index: The round; the fold with this number stays unseen in the search.
            None: the search uses all folds.
    """

    campaign_name: str
    method_name: str
    round_index: int | None

    def __post_init__(self) -> None:
        """Check that the database name can be read back into the same three parts.

        Raises:
            ValueError: If a name is empty or has other characters than letters, digits,
                '_' and '-', or if the round is negative.
        """
        for part in (self.campaign_name, self.method_name):
            if not _ALLOWED_PART.fullmatch(part):
                raise ValueError(f"{part!r}: use only letters, digits, '_' and '-'")
        if self.round_index is not None and self.round_index < 0:
            raise ValueError(f"round_index must be >= 0, got {self.round_index}")

    @property
    def database_name(self) -> str:
        """Join the three parts into the name that Optuna stores.

        Returns:
            The name, for example "thesis_jan.search.end_to_end.r0", or with ".all" at
            the end for a search with all folds.
        """
        end = "all" if self.round_index is None else f"r{self.round_index}"
        return f"{self.campaign_name}.search.{self.method_name}.{end}"

    @classmethod
    def from_database_name(cls, database_name: str) -> SearchStudy | None:
        """Reads a study back from the name Optuna stores.

        Args:
            database_name: Any study name found in the database.

        Returns:
            The study, or None if the name was not made by a campaign.
        """
        match = _SEARCH_STUDY.fullmatch(database_name)
        if match is None:
            return None
        round_index = None if match["round"] is None else int(match["round"])
        return cls(match["campaign"], match["method"], round_index)
