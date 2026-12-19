"""Expose the offline suite in pytest's tests/ path and check evidence boundaries."""

from unittest.mock import Mock, patch

from app.services.bias import bias_report as service
from test_audit_next_artifact_freshness import ArtifactFreshnessTest, compare, fixture

__all__ = ["ArtifactFreshnessTest"]


def test_orphaned_validation_hash_is_not_proof_of_absence():
    request, _, prior, _ = fixture("drop_validation", 41, "explicit")
    prior.report_meta.validation_dataset_s3_key = None
    version = Mock()
    assert compare(request, prior, version) == "unknown"
    version.assert_not_called()


def test_scope_check_precedes_any_version_lookup():
    request, _, _, _ = fixture("same", 41, "explicit")
    request.analysis_prefix = "fairness/42/other-run"
    version = Mock()
    with (
        patch.object(service, "find_latest_prefix") as latest,
        patch.object(service, "download_s3_object") as download,
    ):
        candidate = service._reuse_prior_audit(request)
    assert candidate is None
    assert compare(request, candidate, version) == "unknown"
    latest.assert_not_called()
    download.assert_not_called()
    version.assert_not_called()
