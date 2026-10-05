from unittest import TestCase

from verifiable_unlearning.impact.analysis import analyze_artist_impact
from verifiable_unlearning.lineage.graph import LineageGraph, LineageNode


class ImpactAnalysisTests(TestCase):
    def test_report_collects_affected_lineage(self) -> None:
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

        report = analyze_artist_impact(graph, ("monet",))
        self.assertEqual(report.artwork_ids, ("a1",))
        self.assertEqual(report.dataset_version_ids, ("d1",))
        self.assertEqual(report.training_run_ids, ("t1",))
        self.assertEqual(report.model_version_ids, ("m1",))
        self.assertEqual(report.influence_probe_status, "not_collected")

