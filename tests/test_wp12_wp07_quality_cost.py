"""Check that quality/cost joins fail closed on semantic or numerical drift."""
import unittest

from evaluation.wp12_wp07_quality_cost import strict_pairs


class QualityCostTest(unittest.TestCase):
    def setUp(self):
        self.model = dict(scene="paviaU",seed=64,variant="off",factor=1,graph_scale=50,step=60,
                          state="1"*64,band="full",data_protocol="audit",
                          population="3"*64,backend="exact",device="GPU A")
        self.timed = dict(**self.model,boundary="fixed_host_view",p50_ms=12.,p95_ms=14.)

    def test_exact_pair_and_missing_throughput(self):
        pair = strict_pairs([self.model],[self.timed],boundary="fixed_host_view")
        self.assertEqual(pair,[(self.model,self.timed)])
        self.assertNotIn("throughput",pair[0][1])

    def test_each_identity_field_is_independent(self):
        for key,bad in (("scene","xuzhou"),("seed",512),("variant","content"),("factor",2),
                        ("graph_scale",16),("step",62),("state","2"*64),("band","even_retained_positions"),
                        ("data_protocol","other"),("population","4"*64),
                        ("backend","other"),("device","CPU"),("device","GPU B")):
            with self.subTest(key=key,bad=bad):
                row = {**self.timed,key:bad}
                self.assertFalse(strict_pairs([self.model],[row],boundary="fixed_host_view"))

    def test_bounds_can_coexist_without_mixing(self):
        audit={**self.timed,"boundary":"audited_e2e","p50_ms":400.,"p95_ms":410.}
        resident={**self.timed,"boundary":"device_resident","p50_ms":5.,"p95_ms":6.}
        for timing in (audit,resident,self.timed):
            matches=strict_pairs([self.model],[audit,resident,self.timed],boundary=timing["boundary"])
            self.assertEqual(matches,[(self.model,timing)])

    def test_actual_duplicates_are_rejected(self):
        for q,c in (([self.model,self.model],[self.timed]),
                    ([self.model],[self.timed,{**self.timed,"p50_ms":11.}])):
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                strict_pairs(q,c,boundary="fixed_host_view")

    def test_invalid_or_unbound_records_fail_before_aggregation(self):
        for bad in ({"p95_ms":11.},{"boundary":"new_scope"},{"state":""},
                    {"throughput":8.},{"throughput":float("nan"),"throughput_unit":"blocks/s"}):
            with self.assertRaises(ValueError):
                strict_pairs([self.model],[{**self.timed,**bad}],boundary="fixed_host_view")


if __name__ == "__main__":
    unittest.main()
