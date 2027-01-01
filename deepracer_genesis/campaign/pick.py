"""How a pipeline function asks for the settings that the search varies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Protocol
from typing import TypeVar

if TYPE_CHECKING:
    from optuna import Trial

Choice = TypeVar("Choice", bool, int, float, str)


class Pick(Protocol):
    """What a pipeline function gets; every setting needs its own name."""

    def between(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        """Pick a number.

        Args:
            name: The setting's name in the database, for example "learning_rate".
            low: Smallest value that may be tried.
            high: Largest value that may be tried.
            log: Try every order of magnitude equally often, for example for 1e-5 to
                1e-2.

        Returns:
            The value for this try.
        """
        ...

    def whole_number(self, name: str, low: int, high: int, *, log: bool = False) -> int:
        """Pick a whole number.

        Args:
            name: The setting's name in the database, for example "passes".
            low: Smallest value that may be tried.
            high: Largest value that may be tried.
            log: Try every order of magnitude equally often.

        Returns:
            The value for this try.
        """
        ...

    def one_of(self, name: str, *values: Choice) -> Choice:
        """Pick one of a few values.

        Args:
            name: The setting's name in the database, for example "layer_width".
            *values: What may be tried: numbers, texts, True or False.

        Returns:
            The value for this try.
        """
        ...


class OptunaPick:
    """Lets Optuna choose the values, from what earlier tries have shown."""

    def __init__(self, trial: Trial) -> None:
        """Remember which try the values are for.

        Args:
            trial: Optuna's name for one try; it stores the chosen values.
        """
        self._trial = trial

    def between(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        """Pick a number; see `Pick.between`.

        Args:
            name: The setting's name.
            low: Smallest value.
            high: Largest value.
            log: Try every order of magnitude equally often.

        Returns:
            The value for this try.
        """
        return self._trial.suggest_float(name, low, high, log=log)

    def whole_number(self, name: str, low: int, high: int, *, log: bool = False) -> int:
        """Pick a whole number; see `Pick.whole_number`.

        Args:
            name: The setting's name.
            low: Smallest value.
            high: Largest value.
            log: Try every order of magnitude equally often.

        Returns:
            The value for this try.
        """
        return self._trial.suggest_int(name, low, high, log=log)

    def one_of(self, name: str, *values: Choice) -> Choice:
        """Pick one of a few values; see `Pick.one_of`.

        Args:
            name: The setting's name.
            *values: What may be tried.

        Returns:
            The value for this try.
        """
        return self._trial.suggest_categorical(name, values)


class Fixed:
    """Gives back values that you chose, for one training by hand or a first try.

    `end_to_end(Fixed({"learning_rate": 3e-4}))` is the pipeline with that rate.
    """

    def __init__(self, values: Mapping[str, bool | int | float | str]) -> None:
        """Take one value for every name that the pipeline function asks for.

        Args:
            values: The settings by name, for example {"learning_rate": 3e-4}.
        """
        self._values = dict(values)
        self._asked: set[str] = set()

    @property
    def unused(self) -> list[str]:
        """List the names that nobody asked for, probably typing errors.

        Returns:
            The names in alphabetical order.
        """
        return sorted(set(self._values) - self._asked)

    def between(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        """Give back the chosen number; see `Pick.between`.

        Args:
            name: The setting's name.
            low: Smallest value that the search may try.
            high: Largest value that the search may try.
            log: Only matters for a search.

        Returns:
            The chosen value.

        Raises:
            ValueError: If the name has no value or the value is out of the range.
        """
        value = self._value(name)
        if not low <= value <= high:
            raise ValueError(f"{name} = {value} is not between {low} and {high}")
        return value

    def whole_number(self, name: str, low: int, high: int, *, log: bool = False) -> int:
        """Give back the chosen whole number; see `Pick.whole_number`.

        Args:
            name: The setting's name.
            low: Smallest value that the search may try.
            high: Largest value that the search may try.
            log: Only matters for a search.

        Returns:
            The chosen value.

        Raises:
            ValueError: If the name has no value, or the value is out of the range or
                not whole.
        """
        value = self.between(name, low, high)
        if value != int(value):
            raise ValueError(f"{name} = {value} is not a whole number")
        return int(value)

    def one_of(self, name: str, *values: Choice) -> Choice:
        """Give back the chosen one; see `Pick.one_of`.

        Args:
            name: The setting's name.
            *values: What the search may try.

        Returns:
            The chosen value.

        Raises:
            ValueError: If the name has no value or the value is not in the list.
        """
        value = self._value(name)
        if value not in values:
            raise ValueError(f"{name} = {value!r} is not one of {values}")
        return value

    def _value(self, name: str) -> bool | int | float | str:
        """Look up a value and remember that it was needed.

        Args:
            name: The setting's name.

        Returns:
            The value as it was given.

        Raises:
            ValueError: If there is no value for this name.
        """
        if name not in self._values:
            raise ValueError(f"no value for {name!r}, only for {sorted(self._values)}")
        self._asked.add(name)
        return self._values[name]
