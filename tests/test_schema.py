from unittest import TestCase

from sqlalchemy import inspect

from verifiable_unlearning.persistence import create_schema, make_engine


class SchemaTests(TestCase):
    def test_required_tables_are_created(self) -> None:
        engine = make_engine("sqlite+pysqlite:///:memory:")
        create_schema(engine)
        names = set(inspect(engine).get_table_names())
        required = {
            "requests",
            "consent_status",
            "artists",
            "artworks",
            "dataset_versions",
            "training_runs",
            "model_versions",
            "operations",
            "evaluations",
            "generation_logs",
            "audit_events",
            "creator_adapter_artifacts",
            "model_version_adapters",
            "dataset_version_exclusions",
            "dataset_version_derivations",
        }
        self.assertTrue(required.issubset(names), required - names)

