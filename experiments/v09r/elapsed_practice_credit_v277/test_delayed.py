from copy import deepcopy
import unittest

from delayed_route import ArrivalMemory, DelayedMemory, conduct, observed_discrimination


class DelayedPractice(unittest.TestCase):
    def test_result_changes_confidence_without_choosing_winner_by_hand(self):
        table = [((0, -1, 0, 0), [[8, 0, 0], [0, 0, 0]], 0., .5),
                 ((0, -1, 0, 1), [[0, 0, 0], [0, 0, 8]], 0., .5)]
        event = dict(opened=None, new_support=[])
        d = observed_discrimination((0,), table, dict(y=0), event)
        o = observed_discrimination((0,), table, dict(y=2), event)
        self.assertAlmostEqual(d["prior"], .5)
        self.assertAlmostEqual(d["with_result"], .1)
        self.assertAlmostEqual(o["with_result"], .9)
        self.assertAlmostEqual(d["usefulness"], o["usefulness"])
        self.assertEqual(observed_discrimination((0,), table, dict(y=0),
                         dict(opened={"conflict": True}, new_support=[]))["usefulness"], 1.)

    def test_root_evidence_does_not_multiply_with_siblings(self):
        m = DelayedMemory()
        self.assertEqual(m.read((0,), 0), (0., 0))
        for _ in range(15):
            self.assertEqual(m.observe((0,), 0, "root-A", .5)[1], .5)
        self.assertEqual(m.read((0,), 0), (.25, 1))
        m.observe((0,), 0, "root-A", .25)
        self.assertEqual(m.read((0,), 0), (.25, 1))
        m.observe((0,), 0, "root-B", 0.)
        self.assertEqual(m.read((0,), 0), (1 / 6, 2))
        self.assertEqual(m.read((0,), 1), (0., 0))

    def walkway(self, paid):
        direct, delayed = ArrivalMemory(), DelayedMemory()
        raw = dict(id="real-root")
        def advance(raw, name, a, i):
            name = "corner" if name == "root" else "end"
            return dict(id=name), name
        def ask(pool):
            if paid:
                k = next(k for k, (raw, st) in pool if raw["id"] == "end")
                return k, dict(discrimination=dict(usefulness=1.), receipt="complete actual answer in this tiny test")
        search, q = conduct([(raw, "root")], lambda x: x, lambda x: [0], advance,
                            lambda r: r["id"] == "end", lambda x: 0., lambda x: (x,), 0,
                            direct, delayed, 2, 1, 2, ask)
        return direct, delayed, search, q

    def test_delayed_result_writes_only_paid_ancestor_and_changes_next_probe(self):
        direct, delayed, s, q = self.walkway(True)
        self.assertFalse(s["nodes"][1]["goal"])
        self.assertTrue(s["nodes"][2]["goal"])
        self.assertEqual(q[0]["credits"], [dict(child=1, more_steps=1, credit=.5, previous=None, kept=.5)])
        self.assertEqual(delayed.read(("root",), 0), (.25, 1))
        self.assertEqual(delayed.read(("corner",), 0), (0., 0))
        self.assertEqual(delayed.read(("root",), 1), (0., 0))
        self.assertEqual(direct.predict(("root",), 0), (1 / 3, 1))

        def act(d, b):
            s, _ = conduct([(dict(id="new-root"), "root")], lambda x: x, lambda x: [0, 1],
                           lambda r, x, a, i: (dict(id="try"), "gone"),
                           lambda r: False, lambda x: 0., lambda x: (x,), 1,
                           d, b, 1, 1, 1, lambda p: None)
            return s["edges"][0]
        found = act(deepcopy(direct), delayed)
        self.assertEqual(found["without_delay"], (0, 1))
        self.assertEqual(found["action"], 0)
        self.assertEqual(act(deepcopy(direct), None)["action"], 1)
        self.assertEqual(act(deepcopy(direct), self.walkway(False)[1])["action"], 1)

    def test_reaching_without_doing_cannot_create_delayed_feedback(self):
        _, delayed, found, q = self.walkway(False)
        self.assertEqual(found["hit"], [2])
        self.assertEqual(q, [])
        self.assertEqual(delayed.read(("root",), 0), (0., 0))


if __name__ == "__main__":
    unittest.main()
