"""Extension contract for preparing datasets used by native AISBench configs."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal


class DatasetPreparer(ABC):
    """Implement the operation that turns one declared input into a dataset file.

    Set ``input_kind`` to ``"tokenizer"`` only when the source is a local tokenizer
    directory that the experiment manifest can supply. Use ``"file"`` for a
    caller-provided source file, which the experiment runner must never guess.
    """

    input_kind: Literal["tokenizer", "file"] = "file"

    @abstractmethod
    def prepare(self, source: Path, output: Path) -> None:
        """Write a complete dataset to output using source as the input."""
