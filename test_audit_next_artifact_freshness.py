"""Synthetic bias-result reuse checks. No cloud, model, or rendering calls."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from app.schemas.audit import AuditReportMeta, AuditRunResponse
from app.schemas.bias.bias_report import BiasReportRequest
from app.services.bias import bias_report as service

INPUTS = ("model", "audit_dataset", "validation_dataset")
CHANGED = (
    "model_key", "audit_dataset_key", "validation_dataset_key",
    "model_bytes", "audit_dataset_bytes", "validation_dataset_bytes",
    "add_validation", "drop_validation",
)
UNKNOWN = ("no_meta", "no_hash", "no_key", "read_error", "version_error")
CASES = ("same", "same_without_validation", *CHANGED, *UNKNOWN)
ROUTES = ("latest", "explicit")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(case, number, route):
    if case not in CASES or route not in ROUTES:
        raise ValueError("unknown scenario")
    prefix = f"fairness/{number}/run-{number}"
    keys = {name: f"sample/{number}/{name}" for name in INPUTS}
    if case in ("add_validation", "same_without_validation"):
        keys["validation_dataset"] = None
    objects = {k: k.encode() for k in keys.values() if k is not None}
    meta = AuditReportMeta(
        **{f"{name}_s3_key": k for name, k in keys.items()},
        **{f"{name}_sha256": digest(objects[k]) for name, k in keys.items() if k},
        model_file="sample.json", n_features=1, n_categorical_features=0,
        data_n_rows=10, data_n_columns=3, target_column="outcome",
        protected_columns=["group"], protected_in_model={"group": False},
        schema_passed=True, schema_issues=[], run_id=f"run-{number}",
        generated_at_utc="2026-01-01T00:00:00Z", xgboost_version="test",
        python_version="test", limitations=[],
    )
    if case == "no_meta":
        meta = None
    elif case == "no_hash":
        meta.audit_dataset_sha256 = None
    elif case == "no_key":
        meta.model_s3_key = None
    prior = AuditRunResponse(
        audit_id=f"stored-{number}", audit_name="sample", report_meta=meta,
        threshold={"value": 0.5, "method": "manual", "basis": "test", "computed_from": "user_input"},
        n_customers=10, approval_rate=0.5, calibration_source="unavailable",
        performance={}, fairness_by_attribute={}, fairness_summary={},
    )

    # Change keys and content independently, after recording the original evidence.
    if case in ("model_key", "audit_dataset_key", "validation_dataset_key"):
        name = case.removesuffix("_key")
        old = keys[name]
        keys[name] = old + "-copy"
        objects[keys[name]] = objects[old]
    elif case.endswith("_bytes"):
        objects[keys[case.removesuffix("_bytes")]] += b"-replaced"
    elif case == "add_validation":
        keys["validation_dataset"] = "sample/new-validation"
        objects["sample/new-validation"] = b"new"
    elif case == "drop_validation":
        keys["validation_dataset"] = None

    request = BiasReportRequest(
        audit_id=number, audit_name="sample", sensitive_features=["group"], manual_threshold=0.5,
        analysis_prefix=prefix if route == "explicit" else None,
        **{f"{name}_s3_key": k for name, k in keys.items()},
    )
    return request, prefix, prior, objects


def compare(request, prior, version):
    """Test-only policy. Missing optional key and digest together mean no validation set."""
    if prior is None or prior.report_meta is None:
        return "unknown"
    meta = prior.report_meta
    inputs = []
    for name in INPUTS:
        key = getattr(request, name + "_s3_key")
        saved = getattr(meta, name + "_s3_key")
        fingerprint = getattr(meta, name + "_sha256")
        if saved is None and (name != "validation_dataset" or fingerprint is not None):
            return "unknown"
        if key != saved:
            return "mismatch"
        if key is not None:
            if not fingerprint:
                return "unknown"
            inputs.append((key, fingerprint))
    try:
        for key, fingerprint in inputs:
            if version(key) != fingerprint:
                return "mismatch"
    except OSError:
        return "unknown"
    return "match"


class StopBeforeNarration(Exception):
    """End the experiment once the report generator has selected its input."""


def trial(case, number, route, checked):
    request, prefix, prior, objects = fixture(case, number, route)
    calls = Counter()
    reuse = service._reuse_prior_audit
    decisions = []

    def latest(base):
        if base != f"fairness/{number}":
            raise AssertionError("wrong audit scope")
        calls["list"] += 1
        return prefix

    def download(key, destination):
        if key != f"{prefix}/{service.RESULT_FILE_NAME}":
            raise AssertionError("wrong result object")
        calls["get"] += 1
        if case == "read_error":
            raise service.S3DownloadError("simulated read failure")
        path = Path(destination)
        path.write_text(prior.model_dump_json(), encoding="utf-8")
        return path

    def version(key):
        calls["version"] += 1
        if case == "version_error":
            raise OSError("simulated version failure")
        return digest(objects[key])

    def select_result(req):
        candidate = reuse(req)
        if checked:
            decision = compare(req, candidate, version)
        else:
            decision = "available" if candidate is not None else "unavailable"
        decisions.append(decision)
        return candidate if decision in ("match", "available") else None

    def recompute(req, include_report_meta=False):
        if not include_report_meta or req.model_dump() != request.model_dump(exclude={"analysis_prefix"}):
            raise AssertionError("fallback must use the current inputs")
        calls["recompute"] += 1
        # Only the marker is used. No metrics are recomputed.
        return prior.model_copy(update={"audit_id": "recomputed"})

    with (
        patch.object(service, "find_latest_prefix", latest),
        patch.object(service, "download_s3_object", download),
        patch.object(service, "_reuse_prior_audit", select_result),
        patch.object(service, "analyze_fairness_s3", recompute),
        patch.object(service, "_build_narratives", side_effect=StopBeforeNarration) as boundary,
        patch.object(service, "complete", side_effect=AssertionError("unexpected model call")),
        patch.object(service, "upload_s3_object", side_effect=AssertionError("unexpected upload")),
    ):
        try:
            service.generate_bias_report(request)
        except StopBeforeNarration:
            pass
        boundary.assert_called_once()
        chosen = boundary.call_args.args[0].audit_id

    if len(decisions) != 1 or chosen not in (prior.audit_id, "recomputed"):
        raise AssertionError("unexpected report source")
    return decisions[0], chosen == prior.audit_id, calls


def measure(route, checked):
    counts = Counter()
    for number in (41, 42, 43):
        for case in CASES:
            label = "changed" if case in CHANGED else "unknown" if case in UNKNOWN else "same"
            decision, reused, calls = trial(case, number, route, checked)
            counts.update(calls)
            counts[label] += 1
            counts[label + "_reused"] += int(reused)
            counts["held"] += int(decision == "unknown")
    return counts


class ArtifactFreshnessTest(unittest.TestCase):
    def test_matching_inputs(self):
        for route in ROUTES:
            for name, cost in (("same", 3), ("same_without_validation", 2)):
                with self.subTest(route=route, name=name):
                    decision, used, calls = trial(name, 41, route, True)
                    self.assertEqual((decision, used), ("match", True))
                    self.assertEqual(calls["version"], cost)
                    self.assertEqual(calls["recompute"], 0)

    def test_changes_in_keys_or_bytes(self):
        for route in ROUTES:
            for case in CHANGED:
                with self.subTest(route=route, case=case):
                    decision, used, calls = trial(case, 42, route, True)
                    self.assertEqual((decision, used), ("mismatch", False))
                    self.assertEqual(calls["recompute"], 1)
                    expected = INPUTS.index(case.removesuffix("_bytes")) + 1 if case.endswith("_bytes") else 0
                    self.assertEqual(calls["version"], expected)

    def test_missing_evidence_is_not_a_proven_mismatch(self):
        for route in ROUTES:
            for case in UNKNOWN:
                with self.subTest(route=route, case=case):
                    decision, used, calls = trial(case, 43, route, True)
                    self.assertEqual((decision, used), ("unknown", False))
                    self.assertEqual(calls["recompute"], 1)
                    self.assertEqual(calls["version"], int(case == "version_error"))

    def test_original_and_checked_paths(self):
        for route in ROUTES:
            for checked in (False, True):
                with self.subTest(route=route, checked=checked):
                    c = measure(route, checked)
                    self.assertEqual((c["same"], c["changed"], c["unknown"]), (6, 24, 15))
                    self.assertEqual(c["same_reused"], 6)
                    self.assertEqual(c["changed_reused"], 0 if checked else 24)
                    self.assertEqual(c["unknown_reused"], 0 if checked else 12)
                    self.assertEqual(c["held"], 15 if checked else 0)
                    self.assertEqual(c["get"], 45)
                    self.assertEqual(c["list"], 45 if route == "latest" else 0)
                    self.assertEqual(c["version"], 36 if checked else 0)
                    self.assertEqual(c["recompute"], 39 if checked else 3)


if __name__ == "__main__":
    print(json.dumps({f"{route}-{mode}": measure(route, checked)
                      for route in ROUTES for mode, checked in (("original", False), ("checked", True))},
                     indent=2, sort_keys=True))
