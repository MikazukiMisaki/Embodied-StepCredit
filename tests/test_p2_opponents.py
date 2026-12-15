"""Small native-solver runs plus integrity checks on the frozen development receipt."""
from __future__ import annotations

import json
import unittest

import numpy as np
import pyspiel

from scripts.verify_p2_cpu_pool import RECEIPT, verify
from src.p2_opponents import (
    NFSP_SEEDS, RAW_KEYS, check_policy, cpu_specs, materialize_pool, table_sha256, train_averages,
)
from src.p2_stage1_engine import compile_tree, load_p2_game

HAS_UNIVERSAL_POKER = "universal_poker" in pyspiel.registered_names()


class DevelopmentPoolTests(unittest.TestCase):
    def test_slot_assignment_and_receipt_integrity(self):
        self.assertEqual(NFSP_SEEDS, tuple(range(32001, 32006)))
        streams = set()
        for game in ("univ_6r2s", "liars_dice_1x6"):
            specs = cpu_specs(game)
            self.assertEqual([s["seed"] for s in specs], list(range(32006, 32015)))
            self.assertEqual([s["iterations"] for s in specs[:4]], [10000, 10000, 1000, 1000])
            self.assertEqual([s["tau"] for s in specs[2:4]], [0.6, 1.8])
            streams.update(s["domain_seed"] for s in specs)
        self.assertEqual(len(streams), 18)
        data = json.loads(RECEIPT.read_bytes())
        verify(data)
        rows = data["games"]["univ_6r2s"]["opponents"]
        rows[2]["sha256"] = rows[3]["sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify(data)
        rows[2]["sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "hashes changed"):
            verify(data)

    def _pool(self, key):
        tree = compile_tree(key)
        raw = train_averages(tree, mccfr_iters=16, cfr_plus_iters=2)
        pool = materialize_pool(tree, raw)
        self.assertEqual(len({table_sha256(a) for a in pool.values()}), 9)
        self.assertTrue(all(not a.flags.writeable for a in pool.values()))
        unif = tree.legal_masks / tree.legal_masks.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(pool["uniform"], unif)
        for tau in (0.6, 1.8):
            powered = raw["avg_cfr_plus"] ** (1 / tau)
            expected = 0.95 * powered / powered.sum(axis=1, keepdims=True) + 0.05 * unif
            np.testing.assert_allclose(pool[f"cfr_plus_tau_{tau}"], expected, rtol=1e-13)
        for name, pol in pool.items():
            self.assertTrue(np.all(pol >= 0.05 * unif - 1e-15), name)
            self.assertTrue(np.all(pol[~tree.legal_masks] == 0), name)
        return tree, raw, pool

    def test_dice_rules_support_and_duplicate_rejection(self):
        tree, raw, pool = self._pool("liars_dice_1x6")
        first = tree.info_to_idx[(0, "1")]
        after_bid = tree.info_to_idx[(1, "1 1-2")]
        self.assertEqual(pool["conservative_bid"][first].argmax(), 0)
        self.assertEqual(pool["jump_bid"][first].argmax(), 2)
        self.assertEqual(pool["early_challenge"][after_bid].argmax(), 12)
        self.assertEqual(pool["late_challenge"][after_bid].argmax(), 2)
        raw[RAW_KEYS[1]] = raw[RAW_KEYS[0]]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            materialize_pool(tree, raw)
        tainted = pool["uniform"].copy()
        tainted[first, [0, 12]] = [0, tainted[first, 0]]
        with self.assertRaisesRegex(ValueError, "illegal"):
            check_policy(tree, tainted)

    @unittest.skipUnless(HAS_UNIVERSAL_POKER, "universal_poker not compiled")
    def test_poker_pair_checks_then_raises(self):
        tree, _, pool = self._pool("univ_6r2s")
        state = load_p2_game(tree.game_key).new_initial_state()
        for a in (0, 3, 1, 1, 1):
            state.apply_action(a)
        pair = tree.info_to_idx[(0, state.information_state_string())]
        self.assertEqual(pool["slow_play_pair"][pair].argmax(), 1)
        self.assertEqual(pool["polarized"][pair].argmax(), 2)
        self.assertEqual(pool["tempo"][pair].argmax(), 2)
        state.apply_action(1)
        state.apply_action(2)
        facing_raise = tree.info_to_idx[(0, state.information_state_string())]
        self.assertEqual(pool["slow_play_pair"][facing_raise].argmax(), 2)
        self.assertEqual(pool["call_biased"][facing_raise].argmax(), 1)
        self.assertEqual(pool["tempo"][facing_raise].argmax(), 1)


if __name__ == "__main__":
    unittest.main()
