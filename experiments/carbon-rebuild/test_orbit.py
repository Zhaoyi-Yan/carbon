"""Run: python test_orbit.py /path/to/original/kailang-heavy-v6.py"""
from pathlib import Path
from types import ModuleType
import sys
import unittest

from build import build


class Orbit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.np = np
        cls.m = ModuleType('orbit')
        exec(compile(build(SOURCE.read_bytes()), 'orbit.py', 'exec'), cls.m.__dict__)
        cls.cfg = cls.m.DEFAULT_CFG

    def board(self, step=190):
        return self.m.SimState(step, [0.] * 225, [80., 80.],
                               [{'A': 64, 'B': 160}, {'C': 70, 'D': 154}],
                               [{'heavy': [63, 300., 'COLLECTOR'], 'scout': [48, 0., 'COLLECTOR']},
                                {'pirate': [65, 0., 'COLLECTOR']}], [{}, {}])

    def test_disjoint_assignments(self):
        board = self.board()
        mv = self.np.zeros((5, 225))
        rc = self.np.zeros((3, 225))
        mv[2, 63] = 20.
        rc[1, 64] = 12.
        options = self.m._plans(board, 0, mv, rc, {'pirate': 'RIGHT'}, self.cfg, 14)
        self.assertGreater(len(options), 1)
        for a, _ in options:
            self.assertTrue(self.m._valid(board, 0, a))
            self.assertFalse(a.get('heavy') == 'RIGHT' and 'A' in a)
        board.cash[0] = 30.
        for a, _ in self.m._plans(board, 0, mv, rc, {}, self.cfg, 14):
            self.assertLessEqual(len(a.keys() & {'A', 'B'}), 1)

    def test_collision_before_deposit(self):
        b = self.board()
        stay = self.m._step(b, 0, {'heavy': 'RIGHT'}, {}, self.cfg)
        raid = self.m._step(b, 1, {'pirate': 'LEFT'}, {'heavy': 'RIGHT'}, self.cfg)
        self.assertIn('heavy', stay.workers[0])
        self.assertNotIn('heavy', raid.workers[0])
        self.assertEqual(stay.cash[0], 380.)
        self.assertEqual(raid.cash[0], 380.)  # hostile collector credits this base
        self.assertEqual(b.workers[0]['heavy'][1], 300.)

    def test_terminal_ignores_cargo(self):
        b = self.board(298)
        b.workers[1].clear()
        obs = dict(step=298, player=0, carbon=b.carbon, players=b.to_players(), trees={})
        opp = dict(obs, player=1)
        mv = self.np.zeros((5, 225))
        rc = self.np.zeros((3, 225))
        action = self.m._choose(obs, opp, b.carbon, [True]*225, (mv,rc,mv,rc),
                                self.cfg, self.m._CLOCK())
        self.assertEqual(action['heavy'], 'RIGHT')
        finish = self.m._step(b, 0, action, {}, self.cfg)
        self.assertEqual(self.m._economic(finish, 0, self.cfg), 300.)
        self.assertEqual(self.m._economic(self.m._step(b, 0, {}, {}, self.cfg), 0, self.cfg), 0.)

    def test_robust_response(self):
        scores = self.m._paired([1200, -1000, 1250, -1200, 1210, -985], 2)
        self.assertEqual(scores[0], 0)
        self.assertLess(scores[1], 0)
        self.assertGreater(scores[2], 0)

    def test_fresh_start(self):
        b = self.board(0)
        b.workers = [{}, {}]
        obs = dict(step=0, player=0, carbon=b.carbon, players=b.to_players(), trees={})
        a = self.m.agent(obs, self.cfg)
        self.assertTrue(a)
        self.m.agent(dict(obs, player=1), self.cfg)
        self.assertEqual(a, self.m.agent(obs, self.cfg))


if __name__ == '__main__':
    SOURCE = Path(sys.argv.pop(1))
    unittest.main()
