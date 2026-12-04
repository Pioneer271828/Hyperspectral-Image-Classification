"""Independent scalar adjacency and propagation checks for the WP07 radius paths."""
from math import exp
import unittest

import torch

from model.learnable_superpixel_graph import LearnableSuperpixelGraph
from transfer.multiscale_region_graph import MultiRangeBackbone, _GraphForward, _TwoRadiusGraph, _graph_forward


def neighbors(shape, radius, node):
    h, w = shape
    row, col = divmod(node, w)
    return [other for other in range(h*w)
            if max(abs(row-other//w), abs(col-other%w)) <= radius]


def scalar_matrix(shape, radius, tokens=None, query=.7, key=-.3):
    """No dependency on sparse tensors, production offsets, or softmax."""
    count = shape[0] * shape[1]
    w = shape[1]
    result = []
    for i in range(count):
        admitted = neighbors(shape, radius, i)
        if tokens is None:
            values = dict.fromkeys(admitted, 1.0)
        else:
            values = {j: exp(query * tokens[i] * key * tokens[j]
                             - ((i//w-j//w)**2 + (i%w-j%w)**2)/2) for j in admitted}
        total = sum(values.values())
        result.append([values.get(j, 0.0)/total for j in range(count)])
    return result


def scalar_two_hop(weight, i, j):
    return sum(weight[i][mid] * weight[mid][j] for mid in range(len(weight)))


class SharedScalarStages:
    """Identity message transforms to make a two-step impulse calculable by hand."""
    def __init__(self, builder, logit):
        self.learnable_graph = builder
        self.logit = logit

    def range_weights(self, _tokens, _observation):
        return torch.stack((self.logit * 0, self.logit)).softmax(dim=0)

    @staticmethod
    def graph_stage1(features, adjacency, _dataset):
        return torch.sparse.mm(adjacency, features)

    graph_stage2 = graph_stage1

    @staticmethod
    def cnn_stage1(features, _dataset):
        return features

    @staticmethod
    def cnn_stage2(features, _shape, _dataset):
        return features


def run_pair(shape, tokens, impulse, logit):
    builder = _TwoRadiusGraph(LearnableSuperpixelGraph(1, assignment_dim=1, graph_spatial_sigma=1).double())
    with torch.no_grad():
        builder.graph_query.weight.fill_(.7)
        builder.graph_key.weight.fill_(-.3)
    harness = SharedScalarStages(builder, logit)
    context = _GraphForward(harness, ())
    token = _graph_forward.set(context)
    try:
        near = builder._fixed_graph(impulse, shape) if tokens is None else builder._build_graph(tokens, shape)
        q = torch.eye(len(impulse), dtype=impulse.dtype).to_sparse().coalesce()
        _, pixels, _ = MultiRangeBackbone.forward_stages(
            harness, impulse.reshape(1,-1,1), impulse, q, near)
        return builder, near, context.wider_graph, pixels
    finally:
        _graph_forward.reset(token)


class RadiusOracleTest(unittest.TestCase):
    def test_non_saturated_new_endpoint_message_and_gradient(self):
        shape = (1, 5)
        self.assertEqual(neighbors(shape, 1, 0), [0, 1])
        self.assertEqual(neighbors(shape, 2, 0), [0, 1, 2])
        impulse = torch.tensor([[0.], [0.], [0.], [0.], [1.]], dtype=torch.float64, requires_grad=True)
        logit = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        _, near, wide, mixed = run_pair(shape, None, impulse, logit)
        close = scalar_matrix(shape, 1)
        far = scalar_matrix(shape, 2)
        self.assertEqual(scalar_two_hop(close, 0, 4), 0)
        self.assertAlmostEqual(scalar_two_hop(far, 0, 4), 1/15)
        torch.testing.assert_close(near.to_dense(), torch.tensor(close, dtype=near.dtype))
        torch.testing.assert_close(wide.to_dense(), torch.tensor(far, dtype=wide.dtype))
        feature_grad, selector_grad = torch.autograd.grad(mixed[0,0], (impulse, logit))
        self.assertAlmostEqual(float(mixed[0,0]), 1/30)
        self.assertAlmostEqual(float(feature_grad[4,0]), 1/30)
        self.assertAlmostEqual(float(selector_grad), 1/60)

    def test_learned_production_edges_and_gradients_follow_scalar_oracle(self):
        shape = (2, 3)
        values = [-.8, -.3, .15, .4, .65, 1.3]
        tokens = torch.tensor(values, dtype=torch.float64).reshape(-1,1)
        features = torch.arange(6, dtype=torch.float64).reshape(-1,1).requires_grad_()
        logit = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        builder, near, wide, mixed = run_pair(shape, tokens, features, logit)
        close = scalar_matrix(shape, 1, values)
        far = scalar_matrix(shape, 2, values)
        self.assertEqual(near._nnz(), 28)
        self.assertEqual(wide._nnz(), 36)
        torch.testing.assert_close(near.to_dense(), torch.tensor(close, dtype=near.dtype), atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(wide.to_dense(), torch.tensor(far, dtype=wide.dtype), atol=1e-14, rtol=1e-14)
        def prediction(query):
            matrices = [scalar_matrix(shape, r, values, query=query) for r in (1,2)]
            return sum(.5 * scalar_two_hop(a, 0, j) * j for a in matrices for j in range(6))
        self.assertAlmostEqual(float(mixed[0,0]), prediction(.7), places=12)
        grad, = torch.autograd.grad(mixed[0,0], (builder.graph_query.weight,))
        eps = 1e-5
        oracle_grad = (prediction(.7+eps)-prediction(.7-eps))/(2*eps)
        self.assertGreater(abs(oracle_grad), 1e-3)
        self.assertAlmostEqual(float(grad), oracle_grad, places=8)

    def test_one_node_and_saturated_multi_node_have_no_selector_gradient(self):
        for shape in ((1,1), (2,2)):
            with self.subTest(shape=shape):
                count = shape[0]*shape[1]
                features = torch.arange(count, dtype=torch.float64).reshape(-1,1)
                logit = torch.tensor(.25, dtype=torch.float64, requires_grad=True)
                _, near, wide, mixed = run_pair(shape, None, features, logit)
                torch.testing.assert_close(near.to_dense(), wide.to_dense(), atol=0, rtol=0)
                self.assertEqual(near._nnz(), count**2)
                torch.testing.assert_close(mixed, features.mean().expand_as(mixed))
                grad, = torch.autograd.grad(mixed.sum(), (logit,))
                self.assertAlmostEqual(float(grad), 0.0, places=14)


if __name__ == "__main__":
    unittest.main()
