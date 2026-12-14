"""Loaders for the All of Us v9 Olink proteomics release.

Thin wrappers around pandas readers that resolve paths from
:class:`ProteomicsConfig`. Each loader accepts an explicit ``path`` override so
callers (and tests) can point at a local file or buffer without a configured
mount. See ``PROTEOMICS_ANALYSIS_PLAN.md`` §3, §5.2.

Which file to use (§5.2):

- ``load_npx_normalized`` → the combined, cross-batch-harmonized matrix. This is
  the **primary analysis input** (``reps_removed`` by default; pass
  ``with_replicates=True`` for the 127-replicate version used only for
  reproducibility checks).
- ``load_manifest`` → sample metadata (``PlateID``/kit/software + path fields).
- ``load_batch_parquet`` → a single per-batch raw file. **Not** the primary
  input; reach for it only to pull columns the harmonized matrix lacks, chiefly
  ``IntraCV``/``InterCV`` for the §5.2 CV filter, or to audit raw NPX. You do
  **not** reassemble the per-batch files into the matrix — the vendor already
  did that harmonization to produce ``reps_removed``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import pandas as pd

from .config import ProteomicsConfig


def load_manifest(
    config: Optional[ProteomicsConfig] = None,
    *,
    path: Optional[str] = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load ``manifest.tsv`` (sample → plate/kit/software + path fields)."""
    config = config or ProteomicsConfig()
    manifest_path = path or config.manifest_path
    return pd.read_csv(manifest_path, sep="\t", **read_csv_kwargs)


def load_npx_normalized(
    config: Optional[ProteomicsConfig] = None,
    *,
    with_replicates: bool = False,
    path: Optional[str] = None,
    usecols: Optional[Sequence[str]] = None,
    nrows: Optional[int] = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load the cross-batch harmonized long-format NPX matrix.

    Defaults to the analysis-ready ``reps_removed`` file (1 sample/participant).
    Set ``with_replicates=True`` for the replicate-retaining ``normalized`` file.
    ``usecols``/``nrows`` support a cheap column/row-limited preview of the large
    gzipped TSV (the getting-started notebook previews 5,000 rows of 7 columns).
    """
    config = config or ProteomicsConfig()
    if path is None:
        path = config.normalized_path if with_replicates else config.reps_removed_path
    return pd.read_csv(
        path,
        sep="\t",
        usecols=list(usecols) if usecols is not None else None,
        nrows=nrows,
        **read_csv_kwargs,
    )


def load_batch_parquet(
    path: str,
    *,
    columns: Optional[Sequence[str]] = None,
    **read_parquet_kwargs: Any,
) -> pd.DataFrame:
    """Load a single per-LCSET-batch parquet file (raw, within-run NPX).

    ``path`` is the full path to one file under ``npx/parquet/``. Pass
    ``columns`` to pull only what the harmonized matrix lacks (e.g.
    ``["OlinkID", "IntraCV", "InterCV"]``) rather than the whole file. Requires
    ``pyarrow``.
    """
    return pd.read_parquet(
        path,
        columns=list(columns) if columns is not None else None,
        **read_parquet_kwargs,
    )
