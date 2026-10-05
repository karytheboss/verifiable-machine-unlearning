from unittest import TestCase

from scripts.run_cpu_smoke import run_smoke_workflow


class SmokeWorkflowTests(TestCase):
    def test_revoke_and_regrant_workflow(self) -> None:
        result = run_smoke_workflow()
        self.assertEqual(result["revoke"]["desired_revoked"], ["claude-monet"])
        self.assertEqual(result["regrant"]["desired_revoked"], [])
        self.assertTrue(result["audit_valid"])
        self.assertTrue(result["stub_evidence"])

