from __future__ import annotations

import unittest

from verifiable_unlearning.evaluation.generation_plan import scenario_tasks, total_budget


class GenerationPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.names = {f"a{i}": f"Artist {i}" for i in range(10)}
        self.kwargs = dict(
            artist_names=self.names, seeds=[1, 2],
            target_templates=[{"id": str(i), "text": "work by {artist}"} for i in range(4)],
            content_images=[{"id": str(i), "prompt": "photo by {artist}"} for i in range(2)],
            retention_template={"id": "ret", "text": "retained {artist}"},
            retained_ids=["a1", "a2", "a3", "a4"],
        )

    def test_full_and_partial_counts_and_pairing(self) -> None:
        full = scenario_tasks(target_id="a0", full_artists=["a0"], **self.kwargs)
        partial = scenario_tasks(target_id="a0", full_artists=[], **self.kwargs)
        self.assertEqual((len(full), len(partial)), (52, 40))
        self.assertEqual(sum(task["variant"] == "REFERENCE" for task in full), 12)
        self.assertFalse(any(task["variant"] == "REFERENCE" for task in partial))
        self.assertEqual(sum(task["role"] == "retained" for task in full), 16)

    def test_complete_budget_is_436(self) -> None:
        groups = {f"full{i}": range(52) for i in range(3)}
        groups.update({f"partial{i}": range(40) for i in range(7)})
        self.assertEqual(total_budget(groups), 436)

    def test_v2_reduced_plan_is_310(self) -> None:
        kwargs = {**self.kwargs, "target_templates": self.kwargs["target_templates"][:3], "retention_seeds": [1]}
        self.assertEqual(len(scenario_tasks(target_id="a0", full_artists=["a0"], **kwargs)), 38)
        self.assertEqual(len(scenario_tasks(target_id="a0", full_artists=[], **kwargs)), 28)
        groups = {f"full{i}": range(38) for i in range(3)}
        groups.update({f"partial{i}": range(28) for i in range(7)})
        self.assertEqual(total_budget(groups), 310)

    def test_rejects_target_as_retained(self) -> None:
        with self.assertRaises(ValueError):
            scenario_tasks(target_id="a0", full_artists=[], **{**self.kwargs, "retained_ids": ["a0", "a1", "a2", "a3"]})

    def test_small_pilot_does_not_weaken_formal_plan(self) -> None:
        pilot_kwargs = {**self.kwargs, "seeds": [1], "target_templates": self.kwargs["target_templates"][:1], "content_images": self.kwargs["content_images"][:1], "retained_ids": ["a1", "a2", "a3"]}
        with self.assertRaises(ValueError):
            scenario_tasks(target_id="a0", full_artists=["a0"], **pilot_kwargs)
        self.assertEqual(len(scenario_tasks(target_id="a0", full_artists=["a0"], pilot=True, **pilot_kwargs)), 12)


if __name__ == "__main__":
    unittest.main()
