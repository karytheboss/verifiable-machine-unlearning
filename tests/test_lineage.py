from unittest import TestCase

from verifiable_unlearning.lineage.graph import LineageGraph, LineageNode


class LineageGraphTests(TestCase):
    def test_trace_from_artist_to_affected_model(self) -> None:
        graph = LineageGraph()
        artist = LineageNode("artist", "monet")
        artwork = LineageNode("artwork", "a1")
        dataset = LineageNode("dataset_version", "d1")
        run = LineageNode("training_run", "t1")
        model = LineageNode("model_version", "m1")
        graph.add(artist, "created", artwork)
        graph.add(artwork, "included_in", dataset)
        graph.add(dataset, "used_by", run)
        graph.add(run, "produced", model)
        self.assertEqual(graph.descendants(artist, kind="model_version"), (model,))

