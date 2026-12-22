"""Pod-only data split and reporting tests. No dataset download required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pilot import data
from pilot.analysis import ARMS, contrast, decision, summarize
from pilot.run import choices_for


def fixture():
    questions, labels, pairs = [], [], []
    for i in range(16):
        questions.append(dict(question_id=i, image_id=100+i, question=f"Is there a cat {i//2}?"))
        labels.append(dict(question_id=i, image_id=100+i, answer_type="yes/no",
                           answers=[dict(answer="yes" if i % 2 else "no")]*10))
        if i % 2:
            pairs.append([i-1, i])
    return questions, labels, pairs


class TestData(unittest.TestCase):
    def test_selection(self):
        q, a, p = fixture()
        a[0]["answers"][:3] = [dict(answer="yes")]*3
        q[2]["question"] = "different"
        q[4]["image_id"] = a[4]["image_id"] = 105
        p.append(p[-1])
        result = data.select(q, a, p, 5, 1729)
        self.assertEqual(result, data.select(q, a, p, 5, 1729))
        self.assertEqual({r["question_id"] for pair in result for r in pair}, set(range(6,16)))
        with self.assertRaises(ValueError):
            data.select(q, a, p, 6, 1729)

    def test_no_overlap(self):
        pairs = data.select(*fixture(), 3, 1729)
        with self.assertRaisesRegex(ValueError, "overlap"):
            data.validate(dict(calibration=pairs[:1], replay=pairs[1:2], evaluation=pairs))

    def test_prepare_archives(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q, a, p = fixture()
            for name, obj in zip(data.FILES, (dict(questions=q), dict(annotations=a), p)):
                with ZipFile(root/name, "w") as z:
                    z.writestr("data.json", json.dumps(obj))
            with ZipFile(root/"val2014.zip", "w") as z:
                for r in q:
                    z.writestr("val2014/"+data.image_name(r), str(r["image_id"]))
            with patch("sys.argv", ["data", tmp, "--smoke", "--images", "archive"]):
                data.main()
            m = json.loads((root/"smoke.json").read_text())
            data.validate(m)
            self.assertEqual(len(m["calibration"]), 2)
            self.assertEqual(len(m["evaluation"]), 2)

    def test_choices(self):
        class Tokenizer:
            def __call__(self, text, **kwargs):
                self.input_ids = [1]+{"A": [], "A Yes": [2], "A No": [3], "B": [], "B Yes": [2,3]}[text]
                return self
        self.assertEqual(choices_for(Tokenizer(), "A"), [2, 3])
        with self.assertRaises(ValueError):
            choices_for(Tokenizer(), "B")


class TestScores(unittest.TestCase):
    def test_bootstrap(self):
        self.assertEqual(contrast([1]*4, [0]*4, 100)["lower"], 100)
        c = contrast([1, 1, 0, 1], [1, 0, 1, 0], 100)
        self.assertEqual((c["pp"], c["wins"], c["losses"]), (25, 2, 1))

    def test_rules(self):
        def ci(pp, lower, upper):
            return dict(pp=pp, lower=lower, upper=upper)
        gap, gain = ci(10, 5, 15), ci(4, 1, 7)
        for args, word in [((59, gap, gap, gain), "teacher"),
                           ((70, gap, ci(2,1,4), gain), "deprioritize"),
                           ((70, gap, ci(6,-1,12), gain), "gap inconclusive"),
                           ((70, gap, gap, gain), "replicate"),
                           ((70, gap, gap, ci(-1,-2,0)), "stop"),
                           ((70, gap, gap, ci(2,1,4)), "recovery inconclusive")]:
            self.assertIn(word, decision(*args))

    def test_report(self):
        m = dict(evaluation=data.select(*fixture(), 4, 1234), smoke=True)
        rows = []
        for pair in m["evaluation"]:
            for sample in pair:
                arms = {name: dict(answer=sample["label"] if name == "native" else "yes",
                                   ms=20, peak_mib=1) for name in ARMS}
                rows.append(dict(**sample, arms=arms))
        report = summarize(rows, m, draws=100)
        self.assertEqual(report["decision"], "smoke only")
        self.assertEqual(report["scores"]["static"]["individual_pct"], 50)
        self.assertEqual(report["scores"]["static"]["pair_pct"], 0)
        self.assertEqual(report["paired_differences"]["native-static"]["pp"], 100)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], m)
        with self.assertRaises(ValueError):
            summarize(rows[::-1], m)
