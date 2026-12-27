"""Optional Polars integration helpers for IndoSlang-NLP (lazy-imported)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from indoslang.normalizer import IndoNormalizer


def _require_polars() -> Any:
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Polars is not installed. Install with: pip install 'indoslang-nlp[polars]'"
        ) from exc
    return pl


def normalize_polars_series(series: Any, normalizer: IndoNormalizer | None = None) -> Any:
    """Normalize a Polars `Series` of strings and return a new `Series`."""
    from indoslang.normalizer import IndoNormalizer

    pl = _require_polars()
    norm = normalizer or IndoNormalizer()
    values = [norm.normalize(v) for v in series.to_list()]
    return pl.Series(name=series.name, values=values)


def normalize_polars_df(
    df: Any,
    column: str,
    output_column: str | None = None,
    normalizer: IndoNormalizer | None = None,
) -> Any:
    """Return a Polars `DataFrame` with an added normalized text column."""
    from indoslang.normalizer import IndoNormalizer

    pl = _require_polars()
    norm = normalizer or IndoNormalizer()
    out_col = output_column or f"{column}_normalized"
    values = [norm.normalize(v) for v in df[column].to_list()]
    return df.with_columns(pl.Series(name=out_col, values=values))
