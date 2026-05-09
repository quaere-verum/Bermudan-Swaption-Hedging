from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption


@dataclass(frozen=True)
class StageInstrumentUniverse:
    """Candidate semi-static hedge instruments for one Bermudan stage."""

    instruments: tuple[Any, ...]
    metadata: pd.DataFrame


@dataclass(frozen=True)
class LinearCombinationInstrument:
    """
    Hedge instrument represented as a fixed linear combination of components.

    This is used for diagnostic straddles, strangles, and butterflies while
    still keeping the accounting engine in charge of cashflows and MTM.
    """

    instrument_id: str
    components: tuple[Any, ...]
    weights: np.ndarray

    @property
    def maturity_time(self) -> float:
        end_times = [_instrument_end_time(component) for component in self.components]
        finite = [float(time) for time in end_times if time is not None]
        return max(finite) if finite else 0.0

    @property
    def expiry_time(self) -> float:
        return self.maturity_time

    def value_batch(self, valuation_time: float, state: MarketStateBatch, model) -> np.ndarray:
        values = np.zeros(state.batch_shape, dtype=np.float64)
        for weight, component in zip(self.weights, self.components, strict=True):
            values += float(weight) * component.value_batch(valuation_time, state, model)
        return values

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model,
    ) -> np.ndarray:
        values = np.zeros(state_end.batch_shape, dtype=np.float64)
        for weight, component in zip(self.weights, self.components, strict=True):
            values += float(weight) * component.cashflow_batch(start_time, end_time, state_start, state_end, model)
        return values

    def settlement_value_batch(self, settlement_time: float, state: MarketStateBatch, model) -> np.ndarray:
        values = np.zeros(state.batch_shape, dtype=np.float64)
        for weight, component in zip(self.weights, self.components, strict=True):
            values += float(weight) * component.settlement_value_batch(settlement_time, state, model)
        return values


def build_stage_instrument_universe(
    *,
    config: dict[str, Any],
    step_index: int,
    start_time: float,
    exercise_time: float,
    target,
    anchor_state: MarketStateBatch,
    inner_model,
) -> StageInstrumentUniverse:
    """
    Build a configurable rich semi-static instrument universe for a stage.

    The generated instruments are plain repo instruments, so fitted regression
    coefficients map directly to hedge-book positions.
    """

    name = config.get("name", "vanilla_bond_option")
    if name in {"vanilla", "vanilla_bond_option", None}:
        return StageInstrumentUniverse(instruments=(), metadata=pd.DataFrame())
    named_universes = {
        "coterminal_swaptions",
        "universe_a_coterminal_swaptions",
        "adjacent_tenor_swaptions",
        "universe_b_adjacent_tenor_swaptions",
        "bond_options",
        "universe_c_bond_options",
        "hybrid",
        "universe_d_hybrid",
        "straddle_strangle_diagnostics",
        "universe_e_straddle_strangle_diagnostics",
    }
    if name in named_universes:
        return _build_named_stage_universe(
            name=name,
            config=config,
            step_index=step_index,
            start_time=start_time,
            exercise_time=exercise_time,
            target=target,
            anchor_state=anchor_state,
            inner_model=inner_model,
        )
    if name != "rich_swaption_grid":
        raise ValueError(f"Unsupported semi-static instrument universe: {name!r}")

    rows: list[dict[str, Any]] = []
    instruments: list[Any] = []
    final_maturity = float(target.underlying_swap.maturity_time)
    payment_frequency = float(target.underlying_swap.payment_frequency)
    notional = float(target.underlying_swap.notional)

    if bool(config.get("include_cash", True)):
        instrument_id = f"rich_step{step_index}_cash_zcb_mat{_format_float(exercise_time)}"
        instruments.append(ZeroCouponBond(instrument_id=instrument_id, maturity_time=exercise_time, notional=1.0))
        rows.append(
            _metadata_row(
                step_index=step_index,
                instrument_id=instrument_id,
                instrument_class="zero_coupon_bond",
                component="cash",
                option_type="",
                expiry=np.nan,
                effective=np.nan,
                maturity=exercise_time,
                tenor=np.nan,
                strike=np.nan,
                strike_offset_bps=np.nan,
            )
        )

    expiry_offsets = [float(x) for x in config.get("expiry_offsets_years", [0.0])]
    if bool(config.get("include_adjacent_expiries", False)):
        expiry_offsets = sorted(set(expiry_offsets + [-1.0, 1.0]))
    tenor_offsets = [float(x) for x in config.get("tenor_offsets_years", [0.0])]
    if bool(config.get("include_adjacent_tenors", False)):
        tenor_offsets = sorted(set(tenor_offsets + [-1.0, 1.0]))
    strike_offsets_bps = [float(x) for x in config.get("strike_offsets_bps", [0.0])]
    option_types = ["payer", "receiver"] if bool(config.get("include_payer_receiver", True)) else [target.option_type]

    for expiry_offset in expiry_offsets:
        expiry = float(exercise_time + expiry_offset)
        if expiry <= start_time + 1.0e-12:
            continue
        max_expiry = float(config.get("max_expiry", final_maturity))
        if expiry > max_expiry + 1.0e-12:
            continue

        maturity_candidates = []
        if bool(config.get("include_coterminal_swaptions", True)):
            maturity_candidates.append(final_maturity)
        for tenor_offset in tenor_offsets:
            maturity_candidates.append(final_maturity + tenor_offset)
        maturity_candidates = sorted(set(round(float(x), 10) for x in maturity_candidates))

        for maturity in maturity_candidates:
            maturity = float(maturity)
            if maturity <= expiry + 1.0e-12:
                continue
            max_maturity = float(config.get("max_maturity", max(final_maturity + 1.0, maturity)))
            if maturity > max_maturity + 1.0e-12:
                continue

            atm_swap = VanillaSwap(
                instrument_id=f"rich_step{step_index}_atm_swap_exp{_format_float(expiry)}_mat{_format_float(maturity)}",
                effective_time=expiry,
                maturity_time=maturity,
                fixed_rate=float(target.underlying_swap.fixed_rate),
                notional=notional,
                payment_frequency=payment_frequency,
                payer=True,
            )
            atm = float(inner_model.swap_rate_batch(anchor_state.time, anchor_state, atm_swap)[0])
            for strike_offset_bps in strike_offsets_bps:
                strike = atm + strike_offset_bps * 1.0e-4
                for option_type in option_types:
                    payer = option_type == "payer"
                    swap = VanillaSwap(
                        instrument_id=(
                            f"rich_step{step_index}_{option_type}_underlying_"
                            f"exp{_format_float(expiry)}_mat{_format_float(maturity)}_"
                            f"k{_format_float(strike)}"
                        ),
                        effective_time=expiry,
                        maturity_time=maturity,
                        fixed_rate=float(strike),
                        notional=notional,
                        payment_frequency=payment_frequency,
                        payer=payer,
                    )
                    instrument_id = (
                        f"rich_step{step_index}_{option_type}_swaption_"
                        f"exp{_format_float(expiry)}_mat{_format_float(maturity)}_"
                        f"k{_format_float(strike)}"
                    )
                    instruments.append(
                        EuropeanSwaption(
                            instrument_id=instrument_id,
                            expiry_time=expiry,
                            underlying_swap=swap,
                            option_type=option_type,
                        )
                    )
                    rows.append(
                        _metadata_row(
                            step_index=step_index,
                            instrument_id=instrument_id,
                            instrument_class="european_swaption",
                            component="option",
                            option_type=option_type,
                            expiry=expiry,
                            effective=expiry,
                            maturity=maturity,
                            tenor=maturity - expiry,
                            strike=strike,
                            strike_offset_bps=strike_offset_bps,
                        )
                    )

    if bool(config.get("include_linear_swaps", False)):
        for tenor_offset in tenor_offsets:
            maturity = final_maturity + tenor_offset
            if maturity <= exercise_time + 1.0e-12:
                continue
            atm_swap = VanillaSwap(
                instrument_id=f"rich_step{step_index}_linear_swap_{_format_float(exercise_time)}_{_format_float(maturity)}",
                effective_time=exercise_time,
                maturity_time=float(maturity),
                fixed_rate=float(target.underlying_swap.fixed_rate),
                notional=notional,
                payment_frequency=payment_frequency,
                payer=target.option_type == "payer",
            )
            fixed_rate = float(inner_model.swap_rate_batch(anchor_state.time, anchor_state, atm_swap)[0])
            swap = VanillaSwap(
                instrument_id=f"rich_step{step_index}_linear_swap_mat{_format_float(float(maturity))}",
                effective_time=exercise_time,
                maturity_time=float(maturity),
                fixed_rate=fixed_rate,
                notional=notional,
                payment_frequency=payment_frequency,
                payer=target.option_type == "payer",
            )
            instruments.append(swap)
            rows.append(
                _metadata_row(
                    step_index=step_index,
                    instrument_id=swap.instrument_id,
                    instrument_class="vanilla_swap",
                    component="linear_swap",
                    option_type="",
                    expiry=np.nan,
                    effective=exercise_time,
                    maturity=float(maturity),
                    tenor=float(maturity - exercise_time),
                    strike=fixed_rate,
                    strike_offset_bps=np.nan,
                )
            )

    metadata = pd.DataFrame(rows)
    max_instruments = config.get("max_instruments_per_stage")
    if max_instruments is not None and len(instruments) > int(max_instruments):
        instruments = instruments[: int(max_instruments)]
        metadata = metadata.iloc[: int(max_instruments)].reset_index(drop=True)
    return StageInstrumentUniverse(instruments=tuple(instruments), metadata=metadata)


def _build_named_stage_universe(
    *,
    name: str,
    config: dict[str, Any],
    step_index: int,
    start_time: float,
    exercise_time: float,
    target,
    anchor_state: MarketStateBatch,
    inner_model,
) -> StageInstrumentUniverse:
    rows: list[dict[str, Any]] = []
    instruments: list[Any] = []
    final_maturity = float(target.underlying_swap.maturity_time)
    option_types = ["payer", "receiver"]

    if bool(config.get("include_cash", True)):
        _append_cash_instrument(
            instruments=instruments,
            rows=rows,
            step_index=step_index,
            exercise_time=exercise_time,
        )

    include_a = name in {
        "coterminal_swaptions",
        "universe_a_coterminal_swaptions",
        "hybrid",
        "universe_d_hybrid",
    }
    include_b = name in {
        "adjacent_tenor_swaptions",
        "universe_b_adjacent_tenor_swaptions",
        "hybrid",
        "universe_d_hybrid",
    }
    include_c = name in {"bond_options", "universe_c_bond_options", "hybrid", "universe_d_hybrid"}
    include_e = name in {"straddle_strangle_diagnostics", "universe_e_straddle_strangle_diagnostics"}

    if include_a:
        strike_spec = _strike_specs(
            anchor_state=anchor_state,
            inner_model=inner_model,
            target=target,
            expiry=exercise_time,
            maturity=final_maturity,
            include_bermudan_strike=True,
        )
        _append_swaption_grid(
            instruments=instruments,
            rows=rows,
            step_index=step_index,
            component="coterminal_swaption",
            expiry=exercise_time,
            maturity=final_maturity,
            strikes=strike_spec,
            option_types=option_types,
            target=target,
        )

    if include_b:
        for maturity in _adjacent_tenor_maturities(target, step_index, exercise_time, final_maturity):
            strike_spec = _strike_specs(
                anchor_state=anchor_state,
                inner_model=inner_model,
                target=target,
                expiry=exercise_time,
                maturity=maturity,
                include_bermudan_strike=abs(maturity - final_maturity) <= 1.0e-10,
            )
            _append_swaption_grid(
                instruments=instruments,
                rows=rows,
                step_index=step_index,
                component="adjacent_tenor_swaption" if abs(maturity - final_maturity) > 1.0e-10 else "coterminal_swaption",
                expiry=exercise_time,
                maturity=maturity,
                strikes=strike_spec,
                option_types=option_types,
                target=target,
            )

    if include_c:
        for bond_maturity in _bond_option_maturities(target, step_index, exercise_time, final_maturity):
            _append_bond_options(
                instruments=instruments,
                rows=rows,
                step_index=step_index,
                expiry=exercise_time,
                bond_maturity=bond_maturity,
                anchor_state=anchor_state,
                inner_model=inner_model,
            )

    if include_e:
        strike_spec = _strike_specs(
            anchor_state=anchor_state,
            inner_model=inner_model,
            target=target,
            expiry=exercise_time,
            maturity=final_maturity,
            include_bermudan_strike=False,
        )
        _append_synthetic_coterminal_options(
            instruments=instruments,
            rows=rows,
            step_index=step_index,
            expiry=exercise_time,
            maturity=final_maturity,
            target=target,
            atm=float(strike_spec["atm"]),
        )

    metadata = pd.DataFrame(rows)
    max_instruments = config.get("max_instruments_per_stage")
    if max_instruments is not None and len(instruments) > int(max_instruments):
        instruments = instruments[: int(max_instruments)]
        metadata = metadata.iloc[: int(max_instruments)].reset_index(drop=True)
    return StageInstrumentUniverse(instruments=tuple(instruments), metadata=metadata)


def _append_cash_instrument(
    *,
    instruments: list[Any],
    rows: list[dict[str, Any]],
    step_index: int,
    exercise_time: float,
) -> None:
    instrument_id = f"universe_step{step_index}_cash_zcb_mat{_format_float(exercise_time)}"
    instruments.append(ZeroCouponBond(instrument_id=instrument_id, maturity_time=exercise_time, notional=1.0))
    rows.append(
        _metadata_row(
            step_index=step_index,
            instrument_id=instrument_id,
            instrument_class="zero_coupon_bond",
            component="cash",
            option_type="",
            expiry=np.nan,
            effective=np.nan,
            maturity=exercise_time,
            tenor=np.nan,
            strike=np.nan,
            strike_offset_bps=np.nan,
        )
    )


def _append_swaption_grid(
    *,
    instruments: list[Any],
    rows: list[dict[str, Any]],
    step_index: int,
    component: str,
    expiry: float,
    maturity: float,
    strikes: dict[str, float],
    option_types: list[str],
    target,
) -> None:
    notional = float(target.underlying_swap.notional)
    payment_frequency = float(target.underlying_swap.payment_frequency)
    for strike_label, strike in strikes.items():
        for option_type in option_types:
            payer = option_type == "payer"
            swap = VanillaSwap(
                instrument_id=(
                    f"{component}_step{step_index}_{option_type}_underlying_"
                    f"exp{_format_float(expiry)}_mat{_format_float(maturity)}_k{_format_float(strike)}"
                ),
                effective_time=expiry,
                maturity_time=maturity,
                fixed_rate=float(strike),
                notional=notional,
                payment_frequency=payment_frequency,
                payer=payer,
            )
            instrument_id = (
                f"{component}_step{step_index}_{option_type}_swaption_"
                f"exp{_format_float(expiry)}_mat{_format_float(maturity)}_{strike_label}"
            )
            instruments.append(
                EuropeanSwaption(
                    instrument_id=instrument_id,
                    expiry_time=expiry,
                    underlying_swap=swap,
                    option_type=option_type,
                )
            )
            rows.append(
                _metadata_row(
                    step_index=step_index,
                    instrument_id=instrument_id,
                    instrument_class="european_swaption",
                    component=component,
                    option_type=option_type,
                    expiry=expiry,
                    effective=expiry,
                    maturity=maturity,
                    tenor=maturity - expiry,
                    strike=float(strike),
                    strike_offset_bps=_strike_label_to_bps(strike_label),
                )
            )


def _append_bond_options(
    *,
    instruments: list[Any],
    rows: list[dict[str, Any]],
    step_index: int,
    expiry: float,
    bond_maturity: float,
    anchor_state: MarketStateBatch,
    inner_model,
) -> None:
    bond_prices = inner_model.bond_price_batch(
        anchor_state.time,
        anchor_state,
        np.asarray([expiry, bond_maturity], dtype=np.float64),
    )[0]
    forward = float(bond_prices[1] / max(bond_prices[0], 1.0e-14))
    for ratio in [0.95, 0.975, 1.0, 1.025, 1.05]:
        strike = forward * ratio
        for option_type in ["call", "put"]:
            instrument_id = (
                f"bond_option_step{step_index}_{option_type}_"
                f"exp{_format_float(expiry)}_mat{_format_float(bond_maturity)}_"
                f"ratio{_format_float(ratio)}"
            )
            instruments.append(
                ZeroCouponBondOption(
                    instrument_id=instrument_id,
                    expiry_time=expiry,
                    bond_maturity_time=bond_maturity,
                    strike=float(strike),
                    option_type=option_type,
                    notional=1.0,
                )
            )
            rows.append(
                _metadata_row(
                    step_index=step_index,
                    instrument_id=instrument_id,
                    instrument_class="zero_coupon_bond_option",
                    component="bond_option",
                    option_type=option_type,
                    expiry=expiry,
                    effective=np.nan,
                    maturity=bond_maturity,
                    tenor=bond_maturity - expiry,
                    strike=float(strike),
                    strike_offset_bps=np.nan,
                )
            )


def _append_synthetic_coterminal_options(
    *,
    instruments: list[Any],
    rows: list[dict[str, Any]],
    step_index: int,
    expiry: float,
    maturity: float,
    target,
    atm: float,
) -> None:
    notional = float(target.underlying_swap.notional)
    payment_frequency = float(target.underlying_swap.payment_frequency)

    def make_swaption(option_type: str, strike: float, suffix: str) -> EuropeanSwaption:
        swap = VanillaSwap(
            instrument_id=(
                f"synthetic_component_step{step_index}_{option_type}_{suffix}_"
                f"exp{_format_float(expiry)}_mat{_format_float(maturity)}"
            ),
            effective_time=expiry,
            maturity_time=maturity,
            fixed_rate=float(strike),
            notional=notional,
            payment_frequency=payment_frequency,
            payer=option_type == "payer",
        )
        return EuropeanSwaption(
            instrument_id=f"synthetic_component_step{step_index}_{option_type}_{suffix}",
            expiry_time=expiry,
            underlying_swap=swap,
            option_type=option_type,
        )

    combos: list[tuple[str, list[EuropeanSwaption], list[float], float]] = []
    combos.append(
        (
            "atm_straddle",
            [make_swaption("payer", atm, "atm"), make_swaption("receiver", atm, "atm")],
            [1.0, 1.0],
            0.0,
        )
    )
    for width_bps in [25.0, 50.0]:
        dk = width_bps * 1.0e-4
        combos.append(
            (
                f"strangle_{int(width_bps)}bp",
                [make_swaption("payer", atm + dk, f"plus{int(width_bps)}"), make_swaption("receiver", atm - dk, f"minus{int(width_bps)}")],
                [1.0, 1.0],
                width_bps,
            )
        )
        combos.append(
            (
                f"payer_butterfly_{int(width_bps)}bp",
                [
                    make_swaption("payer", atm - dk, f"bfly_minus{int(width_bps)}"),
                    make_swaption("payer", atm, f"bfly_atm{int(width_bps)}"),
                    make_swaption("payer", atm + dk, f"bfly_plus{int(width_bps)}"),
                ],
                [1.0, -2.0, 1.0],
                width_bps,
            )
        )

    for component, components, weights, width_bps in combos:
        instrument_id = f"synthetic_coterminal_step{step_index}_{component}"
        instruments.append(
            LinearCombinationInstrument(
                instrument_id=instrument_id,
                components=tuple(components),
                weights=np.asarray(weights, dtype=np.float64),
            )
        )
        rows.append(
            _metadata_row(
                step_index=step_index,
                instrument_id=instrument_id,
                instrument_class="synthetic_swaption_combo",
                component=component,
                option_type="linear_combo",
                expiry=expiry,
                effective=expiry,
                maturity=maturity,
                tenor=maturity - expiry,
                strike=atm,
                strike_offset_bps=width_bps,
            )
        )


def _strike_specs(
    *,
    anchor_state: MarketStateBatch,
    inner_model,
    target,
    expiry: float,
    maturity: float,
    include_bermudan_strike: bool,
) -> dict[str, float]:
    atm_swap = VanillaSwap(
        instrument_id=f"atm_swap_exp{_format_float(expiry)}_mat{_format_float(maturity)}",
        effective_time=expiry,
        maturity_time=maturity,
        fixed_rate=float(target.underlying_swap.fixed_rate),
        notional=float(target.underlying_swap.notional),
        payment_frequency=float(target.underlying_swap.payment_frequency),
        payer=True,
    )
    atm = float(inner_model.swap_rate_batch(anchor_state.time, anchor_state, atm_swap)[0])
    strikes: dict[str, float] = {"atm": atm}
    if include_bermudan_strike:
        strikes["bermudan_strike"] = float(target.underlying_swap.fixed_rate)
    for offset_bps in [-100.0, -50.0, -25.0, 25.0, 50.0, 100.0]:
        strikes[f"atm_{int(offset_bps):+d}bp".replace("+", "p").replace("-", "m")] = atm + offset_bps * 1.0e-4
    deduped: dict[str, float] = {}
    seen: set[float] = set()
    for label, strike in strikes.items():
        rounded = round(float(strike), 12)
        if rounded in seen:
            continue
        seen.add(rounded)
        deduped[label] = float(strike)
    deduped["atm"] = atm
    return deduped


def _adjacent_tenor_maturities(target, step_index: int, exercise_time: float, final_maturity: float) -> list[float]:
    exercise_times = np.asarray(target.exercise_times, dtype=np.float64)
    candidates: list[float] = []
    for offset in [1, 2, 3]:
        idx = step_index + offset
        if idx < exercise_times.shape[0]:
            candidates.append(float(exercise_times[idx]))
    candidates.append(float(final_maturity))
    return _unique_valid_maturities(candidates, exercise_time, final_maturity)


def _bond_option_maturities(target, step_index: int, exercise_time: float, final_maturity: float) -> list[float]:
    exercise_times = np.asarray(target.exercise_times, dtype=np.float64)
    candidates: list[float] = []
    for offset in [1, 2]:
        idx = step_index + offset
        if idx < exercise_times.shape[0]:
            candidates.append(float(exercise_times[idx]))
    midpoint = 0.5 * (float(exercise_time) + float(final_maturity))
    candidates.extend([midpoint, float(final_maturity)])
    return _unique_valid_maturities(candidates, exercise_time, final_maturity)


def _unique_valid_maturities(candidates: list[float], exercise_time: float, final_maturity: float) -> list[float]:
    valid = []
    for maturity in candidates:
        maturity = float(maturity)
        if maturity <= exercise_time + 1.0e-12:
            continue
        if maturity > final_maturity + 1.0e-12:
            continue
        valid.append(round(maturity, 10))
    return sorted({float(item) for item in valid})


def _strike_label_to_bps(label: str) -> float:
    if label == "atm":
        return 0.0
    if label == "bermudan_strike":
        return np.nan
    if label.startswith("atm_m") and label.endswith("bp"):
        return -float(label.removeprefix("atm_m").removesuffix("bp"))
    if label.startswith("atm_p") and label.endswith("bp"):
        return float(label.removeprefix("atm_p").removesuffix("bp"))
    return np.nan


def stage_instrument_values(
    instruments: tuple[Any, ...] | list[Any],
    *,
    valuation_time: float,
    state: MarketStateBatch,
    inner_model,
    settlement_aware: bool = False,
) -> np.ndarray:
    """
    Value candidate instruments in batch.

    If ``settlement_aware`` is true, instruments expiring/maturing at the
    valuation time are represented by their realized settlement value. This is
    the correct regression column for a hedge held through the monitor date,
    because accounting credits expiry/maturity cashflows before rebalancing.
    """

    if not instruments:
        return np.zeros((state.n_paths, 0), dtype=np.float64)
    columns = []
    for instrument in instruments:
        maturity = _instrument_end_time(instrument)
        if settlement_aware and maturity is not None and valuation_time >= maturity - 1.0e-12:
            columns.append(instrument.settlement_value_batch(valuation_time, state, inner_model))
        else:
            columns.append(instrument.value_batch(valuation_time, state, inner_model))
    return np.column_stack(columns)


def _instrument_end_time(instrument) -> float | None:
    if hasattr(instrument, "expiry_time"):
        return float(instrument.expiry_time)
    if hasattr(instrument, "maturity_time"):
        return float(instrument.maturity_time)
    return None


def _metadata_row(
    *,
    step_index: int,
    instrument_id: str,
    instrument_class: str,
    component: str,
    option_type: str,
    expiry: float,
    effective: float,
    maturity: float,
    tenor: float,
    strike: float,
    strike_offset_bps: float,
) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "instrument_id": instrument_id,
        "instrument_class": instrument_class,
        "component": component,
        "option_type": option_type,
        "expiry": expiry,
        "effective": effective,
        "maturity": maturity,
        "tenor": tenor,
        "strike": strike,
        "strike_offset_bps": strike_offset_bps,
    }


def _format_float(value: float) -> str:
    return f"{float(value):.10g}".replace("-", "m").replace(".", "p")
