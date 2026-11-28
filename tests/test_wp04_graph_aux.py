from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from joint_baseline import forward
from joint_graph_aux_study import ARMS, load_train, study, validate_items
from joint_supervision import GRAPH_AUX, SupervisionRuntime, supervision_settings
from joint_training import _tree_fingerprint
from model.research_config import ResearchConfig
from model.utils import compute_loss
from research_runtime import hash_file, write_json
from test_joint_supervision import model, optimizer, prepared
from test_joint_training import settings


class GraphAuxiliaryTests(unittest.TestCase):
    def test_graph_aux_matches_independent_two_loss_update(self):
        data = prepared()
        scene = next(iter(data))
        item = data[scene]
        runtime = SupervisionRuntime("x_residual", GRAPH_AUX)
        opts = supervision_settings(settings(), "x_residual", GRAPH_AUX)
        config = ResearchConfig.from_dict(opts["config"])
        first = model(runtime, opts, data)
        oracle = deepcopy(first)
        before = {key:p.detach().clone() for key,p in first.named_parameters()}
        a, b = optimizer(first), optimizer(oracle)
        original_forward = forward

        def ignore_cnn(*args):
            f, g, _ = original_forward(*args)[:3]
            return f, g, object()

        with patch("joint_supervision.forward", side_effect=ignore_cnn):
            update = runtime.train_step(first, a, scene, item, config)
        f,g = forward(oracle,scene,item)[:2]
        expected = (compute_loss(f,item["train_gt_onehot"],item["train_label_mask"])
                    + compute_loss(g,item["train_gt_onehot"],item["train_label_mask"]))
        expected.backward()
        b.step()
        self.assertEqual(update["loss"]["total"], float(expected.detach()))
        self.assertEqual(set(update["loss"]), {"fused_supervised","graph_supervised","total"})
        self.assertEqual(_tree_fingerprint(a.state_dict()), _tree_fingerprint(b.state_dict()))
        for name, parameter in first.named_parameters():
            torch.testing.assert_close(parameter, dict(oracle.named_parameters())[name], rtol=0, atol=0)
            if name.startswith("cnn_heads."):
                self.assertIsNone(parameter.grad)
                self.assertNotIn(parameter,a.state)
                self.assertTrue(torch.equal(parameter,before[name]))
        for prefix in ("backbone.HGNN_Branch.", "backbone.CNN_Branch.", "heads."+scene+".", "hgnn_heads."+scene+"."):
            self.assertTrue(any(not torch.equal(parameter,before[name])
                                for name,parameter in first.named_parameters() if name.startswith(prefix)))
        snapshot, probabilities = runtime.validation_snapshot(first,data)
        for name in data:
            for role in ("train","val"):
                self.assertEqual(set(snapshot["metrics"][name][role]), {"fused","graph"})
                self.assertEqual(set(probabilities[name][role]), {"fused","graph"})

    def test_equal_budget_and_fixed_schedule(self):
        plan = study("full","x")
        self.assertEqual(plan["total_optimizer_updates"], 13527)
        self.assertEqual(len(plan["cases"]),9)
        for seed in (64,512,2048):
            group = [case for case in plan["cases"] if case["seed"]==seed]
            self.assertEqual([case["arm"] for case in group],list(ARMS))
            self.assertEqual(len({case["schedule_sha256"] for case in group}),1)
            self.assertTrue(all(case["optimizer_updates"]==1503 and
                                case["validation_steps"]==list(range(3,1504,30)) for case in group))

    def test_roles_and_missing_independent_approval_are_refused(self):
        data = prepared()
        self.assertEqual(len(validate_items(data, ("train","val"))),3)
        contaminated = deepcopy(data)
        contaminated["paviaU"]["query_samples_gt"] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError,"Unexpected fields"):
            validate_items(contaminated,("train","val"))
        overlap = deepcopy(data)
        for field in ("samples_gt","gt_onehot","label_mask"):
            overlap["paviaU"]["val_"+field] = overlap["paviaU"]["train_"+field]
        with self.assertRaisesRegex(ValueError,"overlap"):
            validate_items(overlap,("train","val"))
        absent = deepcopy(data)
        scene = absent["paviaU"]
        missing = scene["val_samples_gt"]==1
        for field in ("samples_gt","gt_onehot","label_mask"):
            scene["val_"+field][missing] = 0
        with self.assertRaisesRegex(ValueError,"every registered class"):
            validate_items(absent,("train","val"))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            release = directory/"release.json"
            plan = study("full","x")
            write_json(release,dict(schema="wp04_graph_aux_released_roles_v1",scope="heldout_registered_development",
                                    plan_sha256="a"*64,archive_sha256="b"*64,independent_approval_sha256=None))
            with self.assertRaisesRegex(ValueError,"independently reviewed"):
                load_train(directory,hash_file(release),plan,"a"*64)
