from copy import deepcopy
import hashlib
import json
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import torch

from inference import wp10_precision_deployment as wp
from compression.int8_cuda_pointwise import CudaPointwiseExecutionError
from inference.native_deployment import RouteFailure
from scripts.qualify_wp10_cuda_pointwise import compare


class CudaPointwiseQualificationTests(unittest.TestCase):
    def setUp(self):
        self.code = {"source_hash": "a" * 64}
        self.numeric = {"physical_uuid": "GPU-reviewed", "torch": "2.7.1+cu128",
                        "cuda": "12.8", "driver": "reviewed"}
        self.plan = {"resident_inputs": {"sha256": "b" * 64}, "packages": {
            "qat-first": {"weights": {"sha256": "c" * 64}},
            "fp32": {"weights": {"sha256": "d" * 64}},
        }}
        stats = dict(tolerance_violations=0, argmax_changed=0, pixels=3920, probabilities=35280)
        self.proof = dict(schema=wp.CUDA_POINTWISE_PROOF, status="passed", plan_sha256=wp.QAT_PLAN,
                          source_hash=self.code["source_hash"], uuid=self.numeric["physical_uuid"],
                          torch=self.numeric["torch"], cuda=self.numeric["cuda"], driver=self.numeric["driver"],
                          observations_sha256="b"*64, qat_weight_sha256="c"*64, fp32_weight_sha256="d"*64,
                          cpu_qat_archived_exact=True, cpu_fp32_archived_exact=True, boundary_exact=True,
                          guards_inherited_by_all_pixel_decision_identity=True,
                          native_cuda_int_mm_calls=5, integer_cuda_kernel_calls=5,
                          qat_cpu_gpu={h: stats.copy() for h in wp.HEADS},
                          fp32_cpu_gpu={h: stats.copy() for h in wp.HEADS})

    def pinned(self, path, proof=None):
        raw = json.dumps(self.proof if proof is None else proof).encode()
        path.write_bytes(raw)
        return str(path), hashlib.sha256(raw).hexdigest()

    def test_reuses_only_exact_device_software_source_and_weight_identity(self):
        with TemporaryDirectory() as temp:
            pin = self.pinned(Path(temp)/"qualification.json")
            self.assertEqual(wp.read_cuda_pointwise_proof(pin, self.plan, self.numeric, self.code), pin[1])
            cases = [(self.plan, dict(self.numeric, driver="different"), self.code),
                     (self.plan, self.numeric, {"source_hash":"f"*64}),
                     (dict(self.plan, resident_inputs={"sha256":"e"*64}), self.numeric, self.code)]
            for plan, numeric, code in cases:
                with self.assertRaisesRegex(ValueError, "does not qualify"):
                    wp.read_cuda_pointwise_proof(pin, plan, numeric, code)
            Path(pin[0]).write_text("{}")
            with self.assertRaises(ValueError):
                wp.read_cuda_pointwise_proof(pin, self.plan, self.numeric, self.code)

    def test_rejects_tensor_dtype_only_evidence_and_changed_decisions(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"qualification.json"
            variants = [dict(self.proof, integer_cuda_kernel_calls=0),
                        dict(self.proof, boundary_exact=False),
                        dict(self.proof, guards_inherited_by_all_pixel_decision_identity=False)]
            changed = deepcopy(self.proof)
            changed["qat_cpu_gpu"]["cnn"]["argmax_changed"] = 1
            variants.append(changed)
            changed = deepcopy(self.proof)
            changed["fp32_cpu_gpu"]["fused"]["pixels"] = 45
            variants.append(changed)
            for proof in variants:
                with self.assertRaisesRegex(ValueError, "does not qualify"):
                    wp.read_cuda_pointwise_proof(self.pinned(path, proof), self.plan, self.numeric, self.code)

    def test_probability_tolerance_is_separate_from_prediction_agreement(self):
        x = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
        near = torch.tensor([[0.5, 0.5000001]], dtype=torch.float32)
        values = compare([(x, x, x)], [(near, x, x)])
        self.assertEqual(values["fused"]["tolerance_violations"], 0)
        self.assertEqual(values["fused"]["argmax_changed"], 1)
        self.assertEqual(values["cnn"]["argmax_changed"], 0)

    def test_proof_only_qualifies_its_implementation_variant(self):
        with TemporaryDirectory() as temp:
            pin = self.pinned(Path(temp)/"qualification.json", dict(self.proof, variant="optimized"))
            with self.assertRaisesRegex(ValueError, "does not qualify"):
                wp.read_cuda_pointwise_proof(pin, self.plan, self.numeric, self.code)
            self.assertEqual(wp.read_cuda_pointwise_proof(
                pin, self.plan, self.numeric, self.code, cuda_variant="optimized"), pin[1])

    def test_scan_validates_deferred_input_before_returning_outputs(self):
        marks = []

        @contextmanager
        def pending():
            marks.clear()
            yield marks

        layer = SimpleNamespace(pending_inputs=pending, inputs_finite=all)
        requests = [SimpleNamespace(key="last-tile")]
        for observed in ([True, True], [True, False], []):
            def scan(_, mode):
                self.assertEqual(mode, "full")
                marks.extend(observed)
                return {"counts":{"full_calls":1}, "predictions":[1]}

            runtime = SimpleNamespace(run=scan)
            if observed == [True, True]:
                self.assertEqual(wp.run_precision_scan(runtime, requests, layer)["predictions"], [1])
            else:
                with self.assertRaises(RouteFailure) as captured:
                    wp.run_precision_scan(runtime, requests, layer)
                self.assertIsInstance(captured.exception.__cause__, CudaPointwiseExecutionError)
                self.assertEqual(captured.exception.stats["full_calls"], 1)
