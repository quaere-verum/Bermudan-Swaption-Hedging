from __future__ import annotations

from dataclasses import dataclass

from rates_hedging.instruments.base import Instrument


@dataclass(frozen=True)
class InstrumentPortfolio:
    """Simple portfolio container for future benchmark and universe extensions."""

    instruments: list[Instrument]

    @property
    def instrument_ids(self) -> list[str]:
        return [instrument.instrument_id for instrument in self.instruments]
