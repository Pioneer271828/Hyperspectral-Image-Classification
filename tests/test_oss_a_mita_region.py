"""Common-denominator reduction against native region messages and explicit sparse graphs."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from model.checkpoint_io import save_model_checkpoint
from model.graph_state import GraphState
from model.research_config import digest
from research_runtime import tensor_hash
from scripts.audit_wp08_mita_region import layout_negative, released_validation_tiles
from transfer.oss_a_mita_expert_reduction import ExpertReductionAttention, audit_copy, audit_identity, expert_reduction
from transfer.region_message_attention import RegionMessageAttention, RegionMessageVCASAHGCN, load_region_message_checkpoint


def model(classes=3, direction="both"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        return RegionMessageVCASAHGCN(
            {"fixture":classes}, latent_channels=8, adapter_embed_dim=8, graph_mode="static",
            norm_type="group_norm", interaction_mode="gated", interaction_direction=direction,
            region_attention=dict(mode="combined",width=8,landmark_grid=(2,2),top_k=3,query_chunk=2),
        ).eval()


class ExpertReductionTests(unittest.TestCase):
    def test_equivalent_joint_normalization_forward_and_backward_at_large_offsets(self):
        shared = torch.tensor([[1300.,1299.], [-800.,-800.]], dtype=torch.double).requires_grad_()
        raw = torch.tensor([[-1200.,-1300.,-1390.], [-800.,-800.,-802.]], dtype=torch.double).requires_grad_()
        compressed = torch.tensor([[.1,-2.], [4.,3.]], dtype=torch.double).requires_grad_()
        values = torch.arange(12, dtype=torch.double).reshape(2,3,2).requires_grad_()
        actual = expert_reduction(shared, compressed, raw, values)
        joined = torch.cat((shared,raw), dim=1)
        context = torch.cat((compressed.expand(2,-1,-1),values),dim=1)
        expected = (joined.softmax(dim=1)[:,:,None] * context).sum(dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        inputs = (shared,raw,compressed,values)
        a = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
        b = torch.autograd.grad(expected.square().sum(), inputs)
        for left,right in zip(a,b,strict=True):
            torch.testing.assert_close(left,right,atol=1e-11,rtol=1e-11)
        wrong = (shared.softmax(dim=1) @ compressed + (raw.softmax(dim=1)[:,:,None]*values).sum(dim=1)) / 2
        self.assertGreater(float((actual-wrong).detach().abs().max()), .5)

    def test_empty_single_masked_and_oversized_top_k_are_preserved(self):
        native = RegionMessageAttention(4,4,"combined",(2,3),25,2).double()
        alternate = ExpertReductionAttention.from_original(native)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            data = torch.randn(7,4,dtype=torch.double)
        positions = torch.linspace(0.,1.,14,dtype=torch.double).reshape(7,2)
        for valid in ([],[4],[0,2,3,6]):
            with self.subTest(valid=valid):
                mask = torch.zeros(7,dtype=torch.bool)
                mask[valid] = True
                source = data.clone()
                source[~mask] = torch.nan
                source.requires_grad_()
                old, new = {}, {}
                expected = native(source,source,positions,mask,trace=old)
                actual = alternate(source,source,positions,mask,trace=new)
                torch.testing.assert_close(expected,actual,atol=1e-12,rtol=1e-12)
                self.assertEqual(old,new)
                self.assertEqual(new["k"],len(valid))
                self.assertTrue(torch.equal(actual[~mask],torch.zeros_like(actual[~mask])))
                if not valid:
                    self.assertFalse(actual.requires_grad)
                else:
                    a = torch.autograd.grad(expected.square().sum(),source,retain_graph=True)[0]
                    b = torch.autograd.grad(actual.square().sum(),source)[0]
                    torch.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)
                    self.assertTrue(torch.equal(b[~mask],torch.zeros_like(b[~mask])))

    def test_same_weights_irregular_graph_and_direction_full_gradients(self):
        coords = torch.linspace(0,1,14).reshape(7,2)
        cells = torch.tensor([0,1,3,4,6])
        ids = torch.arange(12) % len(cells)
        q_dense = .8*torch.nn.functional.one_hot(cells[ids],7) + .2*torch.nn.functional.one_hot(cells[(ids+1)%len(cells)],7)
        a_dense = torch.eye(7)*.8 + torch.eye(7).roll(1,0)*.2
        q = q_dense.to_sparse().coalesce()
        a = a_dense.to_sparse().coalesce()
        for classes, direction in ((3,"both"),(9,"graph_to_cnn"),(22,"cnn_to_graph")):
            with self.subTest(direction=direction):
                native = model(classes,direction)
                seal = audit_identity(native,"a"*64)
                alternate = audit_copy(native,"a"*64,seal,expected_sha256=digest(seal))
                reported = []
                for network in (native,alternate):
                    x = torch.linspace(-.4,.9,72).reshape(3,4,6).requires_grad_()
                    qvalues = q.values().clone().requires_grad_()
                    avalues = a.values().clone().requires_grad_()
                    qs = torch.sparse_coo_tensor(q.indices(),qvalues,q.shape).coalesce()
                    adjacency = torch.sparse_coo_tensor(a.indices(),avalues,a.shape).coalesce()
                    state = GraphState(qs,adjacency,coords,(3,4)).validate()
                    before = (tensor_hash(qs),tensor_hash(adjacency))
                    out = network("fixture",x,graph_state=state,return_graph_info=True,return_logits=True)
                    loss = sum(head.square().mean() for head in out[:3])
                    grads = torch.autograd.grad(loss,(x,qvalues,avalues,*network.parameters()),allow_unused=True)
                    self.assertEqual(before,(tensor_hash(qs),tensor_hash(adjacency)))
                    self.assertTrue(all(head.shape == (12,classes) for head in out[:3]))
                    reported.append((out,grads))
                first,second=reported
                for left,right in zip(first[0][:3],second[0][:3],strict=True):
                    torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-5)
                for left,right in zip(first[1],second[1],strict=True):
                    self.assertEqual(left is None,right is None)
                    if left is not None:
                        torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-5)
                old_info, new_info = first[0][3]["interaction"], second[0][3]["interaction"]
                self.assertEqual(old_info.keys(), new_info.keys())
                for field in old_info.keys() - {"region_message"}:
                    torch.testing.assert_close(old_info[field], new_info[field], atol=2e-6, rtol=1e-5)
                trace = new_info["region_message"]
                self.assertEqual(old_info["region_message"],trace)
                self.assertEqual(len(trace),2 if direction == "both" else 1)
                self.assertTrue(all(row["valid_regions"] == 5 for row in trace.values()))
                self.assertIsNotNone(second[1][1])
                self.assertIsNotNone(second[1][2])

    def test_stock_checkpoint_load_opt_in_identity_and_false_proof(self):
        native = model()
        with TemporaryDirectory() as scratch:
            weight = Path(scratch)/"stock.pt"
            save_model_checkpoint(native, weight)
            pin = hashlib.sha256(weight.read_bytes()).hexdigest()
            identity = audit_identity(native, pin)
            restored = load_region_message_checkpoint(weight)
            one = audit_copy(native,pin,identity,expected_sha256=digest(identity))
            two = audit_copy(restored,pin,identity,expected_sha256=digest(identity))
            q = torch.eye(4).to_sparse()
            x = torch.linspace(0,1,24).reshape(2,2,6)
            with torch.no_grad():
                for a,b in zip(one("fixture",x,q,q),two("fixture",x,q,q),strict=True):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
            with self.assertRaisesRegex(ValueError,"identity differs"):
                audit_copy(restored,"f"*64,identity,expected_sha256=digest(identity))
            fake = dict(identity,active_directions=["to_pixels"])
            with self.assertRaisesRegex(ValueError,"identity differs"):
                audit_copy(restored,pin,fake,expected_sha256=digest(fake))

    def test_released_devval_stays_inside_the_training_partition(self):
        tiles = [dict(id=i, box=[0,1,i,i+1], partition="train") for i in range(5)]
        scene = SimpleNamespace(plan={"tiles":tiles})
        roles = [dict(tile, role="devval") for tile in tiles]
        self.assertEqual(released_validation_tiles(scene, {"roles":roles}), tiles)
        tiles[3]["partition"] = "test"
        roles[3]["partition"] = "test"
        with self.assertRaisesRegex(ValueError,"membership differs"):
            released_validation_tiles(scene, {"roles":roles})

    def test_layout_counterexample_and_top_k_refusal(self):
        proof = layout_negative([0,1,5,6,7,8,9])
        self.assertEqual(proof["square_layout_rejected_counts"],[0,1,6,7,8,9])
        self.assertEqual(proof["five_region_pooling_delta"],3.5)
        self.assertTrue(proof["default_author_k25_rejected_for_five_regions"])
