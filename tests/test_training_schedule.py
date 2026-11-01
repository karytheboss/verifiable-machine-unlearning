from __future__ import annotations

import unittest

from verifiable_unlearning.data.training_schedule import (
    artist_exposure,
    balanced_artist_schedule,
    extension_parent_schedule_hash,
    select_training_records,
)


class TrainingScheduleTests(unittest.TestCase):
    def test_seven_hundred_steps_cover_all_ten_artists_equally(self) -> None:
        # The manifest is artist-grouped, as the real subset manifest is.
        records = [
            {"artist_id": f"artist-{artist}", "content_sha256": f"{artist}-{image}"}
            for artist in range(10)
            for image in range(100)
        ]
        schedule = balanced_artist_schedule(records, steps=700, seed=20261005)
        self.assertEqual(set(artist_exposure(records, schedule).values()), {70})
        self.assertEqual(len(schedule), 700)
        self.assertEqual(schedule, balanced_artist_schedule(records, steps=700, seed=20261005))

    def test_uneven_artist_splits_are_rejected(self) -> None:
        records = [{"artist_id": "a"}, {"artist_id": "a"}, {"artist_id": "b"}]
        with self.assertRaises(ValueError):
            balanced_artist_schedule(records, steps=2, seed=1)

    def test_reference_schedule_excludes_target_and_balances_retained_artists(self) -> None:
        manifest = [
            {"artist_id": f"artist-{artist}", "split": "artist_train"}
            for artist in range(10)
            for _ in range(100)
        ]
        records = select_training_records(
            manifest,
            required_split="artist_train",
            expected_total=1000,
            exclude_artist="artist-2",
        )
        self.assertEqual(len(records), 900)
        self.assertTrue(all(record["artist_id"] != "artist-2" for record in records))
        schedule = balanced_artist_schedule(records, steps=700, seed=20261005)
        exposure = artist_exposure(records, schedule)
        self.assertNotIn("artist-2", exposure)
        self.assertEqual(len(exposure), 9)
        self.assertEqual(sum(exposure.values()), 700)
        self.assertEqual(set(exposure.values()), {77, 78})

    def test_step_extension_accepts_only_same_completed_recipe(self) -> None:
        import hashlib
        import json

        records = [{"artist_id": "a"} for _ in range(100)]
        parent = {"run": {"seed": 7}, "optimization": {"max_train_steps": 700, "learning_rate": 0.0001}}
        extended = {"run": {"seed": 7}, "optimization": {"max_train_steps": 2400, "learning_rate": 0.0001}}
        expected = hashlib.sha256(json.dumps(
            balanced_artist_schedule(records, steps=700, seed=7), separators=(",", ":")
        ).encode("ascii")).hexdigest()
        self.assertEqual(extension_parent_schedule_hash(parent, extended, checkpoint_step=700,
                                                        records=records, seed=7), expected)
        with self.assertRaises(ValueError):
            extension_parent_schedule_hash(parent, extended, checkpoint_step=600,
                                           records=records, seed=7)
        drifted = {"run": {"seed": 7}, "optimization": {"max_train_steps": 2400, "learning_rate": 0.0002}}
        with self.assertRaises(ValueError):
            extension_parent_schedule_hash(parent, drifted, checkpoint_step=700,
                                           records=records, seed=7)


if __name__ == "__main__":
    unittest.main()
