import unittest
import pandas as pd
from audit import features, summarize
from evidence import verify, packet, REQUIRED
import json
from pathlib import Path

class AuditTests(unittest.TestCase):
    def test_history_is_past_only_and_duplicates_do_not_add_history(self):
        raw=pd.DataFrame({"inspection_id":[1,2,3,4],"license_":[99]*4,
            "inspection_date":["2023-01-01","2024-01-01","2024-01-01","2025-01-01"],
            "risk":["Risk 1 (High)"]*4,"facility_type":["Restaurant"]*4,
            "results":["Pass","Fail","Fail","Pass"]})
        data=features(raw)
        self.assertEqual(data.inspection_id.tolist(),[1,2,4])
        self.assertEqual(data.prior_fail.tolist(),[0,0,1])
        self.assertEqual(data.n.tolist(),[0,1,2])

    def test_gain_uses_same_budget(self):
        s=summarize([{"baseline":20,"challenger":22,"budget":40}])
        self.assertAlmostEqual(s["relative_lift"],.1)
        self.assertEqual(s["review_budget"],40)

    def test_reject_unknown_evidence_and_prose(self):
        for response in ({"citations":["not-real"]},{"citations":[],"note":"unsafe"}):
            with self.assertRaises(ValueError):
                verify(response, {"scope":"audit only"})

    def test_complete_evidence_packet_required(self):
        facts=packet(json.loads((Path(__file__).parent/"results.json").read_text()))
        self.assertEqual(set(facts), REQUIRED)
        ids=sorted(facts)
        self.assertEqual(verify({"citations":ids},facts),facts)
        for omitted in ids:
            with self.subTest(omitted=omitted):
                with self.assertRaises(ValueError):
                    verify({"citations":[i for i in ids if i!=omitted]},facts)
        with self.assertRaises(ValueError):
            verify({"citations":ids+[ids[0]]},facts)

if __name__=="__main__":
    unittest.main()
