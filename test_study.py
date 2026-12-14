"""Data-independent checks for the split policy and error calculations."""

import unittest

import numpy as np
import pandas as pd

from study import (
    ALIASES,
    FULL,
    PAIR,
    SETTINGS,
    SIGNALS,
    TARGET,
    USAGE,
    ids,
    make_inputs,
    metrics,
    splits,
)


class SplitTests(unittest.TestCase):
    """Check feature selection, fold separation and error metrics on synthetic data."""

    def setUp(self):
        """Create an artificial index pattern, with no production measurements."""
        n = 60
        j = np.arange(n)
        self.frame = pd.DataFrame(
            {tag: j + k for k, tag in enumerate(SIGNALS.values())}
        )
        for col in SETTINGS:
            self.frame[col] = j // 10
        self.frame[USAGE] = j
        self.frame["Y"] = j % 2
        self.frame[TARGET] = j / 1000
        for a, b in ALIASES.items():
            self.frame[a] = self.frame[b]
        # Repeat a complete pattern across conditions and separately a pair only.
        self.frame.loc[20, list(SIGNALS.values())] = self.frame.loc[
            0, list(SIGNALS.values())
        ].values
        tags = [SIGNALS[k] for k in PAIR]
        self.frame.loc[40, tags] = self.frame.loc[0, tags].values
        self.x = make_inputs(self.frame)

    def test_inputs_exclude_label_aliases_and_target(self):
        """Check the order of the seven inputs and exclude labels, aliases and usage."""
        self.assertEqual(list(self.x), FULL)
        self.assertEqual(len(FULL), 7)
        self.assertFalse(
            set(SIGNALS.values()).intersection(set(ALIASES) | {"Y", TARGET, USAGE})
        )

    def test_primary_splits(self):
        """Check test coverage and separation of full input patterns."""
        # The fixture has six settings of ten rows each.
        for mode, count in [("inputs", 5), ("usage", 5), ("settings", 6)]:
            blocks = list(splits(self.frame, self.x, mode))
            self.assertEqual(len(blocks), count)
            seen = []
            for _, tr, te, _ in blocks:
                seen.extend(te)
                self.assertFalse(set(ids(self.x.iloc[tr])) & set(ids(self.x.iloc[te])))
            # Comparing lists preserves duplicates, so repeated test rows also fail.
            self.assertEqual(sorted(seen), list(range(len(self.x))))

    def test_pair_sensitivity_is_stricter(self):
        """Verify that a match on D1 and D4 alone excludes a training row."""
        blocks = list(splits(self.frame, self.x, "settings", strict_pair=True))
        for _, tr, te, _ in blocks:
            self.assertFalse(
                set(ids(self.x[PAIR].iloc[tr])) & set(ids(self.x[PAIR].iloc[te]))
            )
            if 0 in te:
                # Row 20 matches all inputs of row 0. Row 40 matches only the pair.
                self.assertNotIn(20, tr)
                self.assertNotIn(40, tr)

    def test_error_sign_and_scale(self):
        """Check the bias sign and error scales against hand calculations."""
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([2.0, 2.0, 4.0])
        # Prediction minus observation gives [1, 0, 1]. The squared errors
        # sum to two, equal to the total squared deviation about the mean.
        s = metrics(y, p)
        self.assertAlmostEqual(s["mae"], 2 / 3)
        self.assertAlmostEqual(s["bias"], 2 / 3)
        self.assertAlmostEqual(s["rmse"], np.sqrt(2 / 3))
        self.assertAlmostEqual(s["r2"], 0.0)


if __name__ == "__main__":
    unittest.main()
