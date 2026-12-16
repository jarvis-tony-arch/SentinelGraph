"""Red-team label handling. EVALUATION ONLY.

Nothing in this package may be imported by feature, model or training code:
the detector is unsupervised, and labels exist only to measure it. A test
enforces this boundary.
"""

import pandas as pd


def compromised_users(redteam: pd.DataFrame) -> set[str]:
    """Return the set of user accounts used by the red team."""
    return {str(user) for user in redteam["user"].unique()}
