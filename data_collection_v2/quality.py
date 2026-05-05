"""Compatibility wrapper for collection scripts.

The learned cost-model package owns scoring logic; this file remains so older
`data_collection_v2` scripts can continue importing `quality` directly.
"""

from learned_cost_model.quality import *  # noqa: F403
