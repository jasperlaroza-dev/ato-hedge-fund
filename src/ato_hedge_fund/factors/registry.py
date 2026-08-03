"""Factor registry — discover, load, and compute factors.

Adapted from Vibe-Trading's registry.py. Each factor module exports:
    __factor_meta__ — FactorMeta dataclass
    compute(panel) -> DataFrame — the factor computation

The registry lazily imports factors on first compute, caches results.
Factors are identified by their id (e.g. "alpha101_001").
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ato_hedge_fund.factors.base import FactorMeta

logger = logging.getLogger("ato_hedge_fund.factors")

_FACTOR_DIR = Path(__file__).parent / "zoo"


class FactorRegistry:
    """Registry of available quant factors."""

    def __init__(self) -> None:
        self._factors: dict[str, tuple[str, FactorMeta]] = {}  # id -> (module_path, meta)
        self._discover()

    def _discover(self) -> None:
        """Scan zoo directories for factor modules."""
        for zoo_dir in _FACTOR_DIR.iterdir():
            if not zoo_dir.is_dir() or zoo_dir.name.startswith("_"):
                continue

            zoo_name = zoo_dir.name
            for py_file in sorted(zoo_dir.glob("*.py")):
                if py_file.name.startswith("__") or py_file.name.startswith("test"):
                    continue

                module_name = py_file.stem
                factor_id = f"{zoo_name}_{module_name}"

                try:
                    # Import to get metadata
                    module = importlib.import_module(
                        f"ato_hedge_fund.factors.zoo.{zoo_name}.{module_name}"
                    )
                    meta_dict = getattr(module, "__factor_meta__", None)
                    if meta_dict is None:
                        continue

                    meta = FactorMeta(
                        id=meta_dict.get("id", factor_id),
                        zoo=zoo_name,
                        theme=meta_dict.get("theme", []),
                        formula_latex=meta_dict.get("formula_latex", ""),
                        columns_required=meta_dict.get("columns_required", ["close"]),
                        min_warmup_bars=meta_dict.get("min_warmup_bars", 25),
                        frequency=meta_dict.get("frequency", ["1D"]),
                        universe=meta_dict.get("universe", ["any"]),
                        notes=meta_dict.get("notes", ""),
                    )
                    self._factors[meta.id] = (
                        f"ato_hedge_fund.factors.zoo.{zoo_name}.{module_name}",
                        meta,
                    )
                except Exception as e:
                    logger.debug("Failed to load factor %s: %s", factor_id, e)

        logger.info("Discovered %d factors", len(self._factors))

    def list_factors(
        self,
        zoo: str | None = None,
        theme: str | None = None,
    ) -> list[str]:
        """List available factor IDs, optionally filtered."""
        result = []
        for fid, (_, meta) in self._factors.items():
            if zoo and meta.zoo != zoo:
                continue
            if theme and theme not in meta.theme:
                continue
            result.append(fid)
        return sorted(result)

    def get_meta(self, factor_id: str) -> FactorMeta | None:
        """Get metadata for a factor."""
        if factor_id not in self._factors:
            return None
        return self._factors[factor_id][1]

    def compute(
        self,
        factor_id: str,
        panel: dict[str, pd.DataFrame],
    ) -> pd.DataFrame | None:
        """Compute a single factor on the data panel.

        Args:
            factor_id: Factor ID (e.g. "alpha101_001")
            panel: Dict of DataFrames keyed by column name (close, open, high, low, volume)

        Returns:
            DataFrame with factor values, or None on error.
        """
        if factor_id not in self._factors:
            logger.error("Unknown factor: %s", factor_id)
            return None

        module_path, meta = self._factors[factor_id]

        try:
            module = importlib.import_module(module_path)
            compute_fn = getattr(module, "compute", None)
            if compute_fn is None:
                logger.error("Factor %s has no compute() function", factor_id)
                return None

            return compute_fn(panel)
        except Exception as e:
            logger.error("Factor %s compute failed: %s", factor_id, e)
            return None

    def compute_all(
        self,
        panel: dict[str, pd.DataFrame],
        factor_ids: list[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Compute multiple factors and return a dict of results.

        Args:
            panel: OHLCV data
            factor_ids: List of factor IDs, or None for all

        Returns:
            Dict of {factor_id: DataFrame}
        """
        ids = factor_ids or self.list_factors()
        results = {}
        for fid in ids:
            result = self.compute(fid, panel)
            if result is not None:
                results[fid] = result
        return results

    def compute_composite(
        self,
        panel: dict[str, pd.DataFrame],
        factor_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Compute multiple factors and combine into a single composite score.

        Normalizes each factor to [-1, 1] using ts_rank, then averages.
        Positive = bullish factor confluence, negative = bearish.
        """
        results = self.compute_all(panel, factor_ids)
        if not results:
            return pd.DataFrame()

        # Normalize each to [-1, 1] via ts_rank * 2 - 1
        from ato_hedge_fund.factors.base import ts_rank
        normalized = []
        for fid, df in results.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                ranked = ts_rank(df, n=50)
                normalized.append(ranked * 2 - 1)

        if not normalized:
            return pd.DataFrame()

        # Average across all factors
        combined = pd.concat(normalized, axis=1).mean(axis=1)
        return combined.to_frame("composite_factor_score")
