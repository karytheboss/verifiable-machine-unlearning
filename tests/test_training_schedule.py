from __future__ import annotations

import unittest

from verifiable_unlearning.data.training_schedule import (
    artist_exposure,
    balanced_artist_schedule,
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


if __name__ == "__main__":
    unittest.main()
