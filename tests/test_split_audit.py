import unittest
from pathlib import Path

from scripts.audit_splits import asin, audit, invalid_dnd_pairs


class SplitAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit(Path(__file__).resolve().parents[1])

    def test_current_ahp_is_product_disjoint_and_reproducible(self):
        a = self.report["ahp_verification"]
        self.assertTrue(a["exact_source_coverage"])
        self.assertTrue(all(a["matches_split_script"].values()))
        self.assertEqual(a["cross_split_asins"], [])
        self.assertEqual(a["source_products"], a["source_unique_asins"])
        overlap = self.report["datasets"]["amazon"]["overlaps"]["train__test"]
        self.assertTrue(all(v["shared_identities"] == 0 for v in overlap.values()))

    def test_asin_is_independent_of_title_and_price(self):
        self.assertEqual(
            asin({"amazon_link": "https://amazon.com/dp/B000BPLNXC?x=1"}),
            asin(
                {
                    "title": "Changed",
                    "link": "https://camelcamelcamel.com/product/B000BPLNXC",
                }
            ),
        )
        self.assertIsNone(asin({"title": "No source identity"}))

    def test_dnd_audit_detects_nonpaired_rows(self):
        import json

        a = {"count": [1, 2, 3], "value": [1, 0, 1]}
        b = {"count": [1, 2, 3], "value": [0, 2, 1]}
        c = {"count": [1, 2, 3], "value": [3, 0, 0]}

        def row(x, y):
            return {"input": json.dumps(x), "partner_input": json.dumps(y)}

        self.assertEqual(invalid_dnd_pairs([row(a, b), row(b, a)]), [])
        self.assertEqual(invalid_dnd_pairs([row(a, b), row(a, c)]), [0])
        self.assertEqual(invalid_dnd_pairs([row(a, b)]), [0])


if __name__ == "__main__":
    unittest.main()
