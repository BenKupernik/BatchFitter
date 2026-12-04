from abc import ABC, abstractmethod

from model.data_input.data.abstract_data import AbstractData


class AbstractReader(ABC):
    """Reads data from a source and returns it as an AbstractData."""

    @abstractmethod
    def read_data(self, source) -> AbstractData:
        """Read data from ``source`` and return it.

        Raises DataError if the source cannot be read or the data does not
        meet the data requirements (see AbstractData).
        """
