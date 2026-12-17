import tempfile
from pathlib import Path
import unittest
import numpy as np
from persisent.dataset import load_split,require_disjoint,model_texts,oversample_indices
from persisent.prepare import normalize,dedup_key
from persisent.experiment_metrics import aggregate_metrics

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def csv(self,name,body):
        p=self.root/name
        p.write_text(body,encoding="utf-8")
        return p
    def test_allowed_and_train_validation_disjoint(self):
        a=load_split(self.csv("train.csv","Comment,Label,source_group\nخوب بود,1,a\nبد بود,0,b\n"))
        b=load_split(self.csv("validation.csv","Comment,Label,source_group\nعالی است,1,c\nضعیف است,0,d\n"))
        require_disjoint(a,b)
        self.assertEqual(a["labels"].tolist(),[1,0])
        self.assertEqual(len(a["sha256"]),64)
        self.assertFalse((self.root/"test.csv").exists())
    def test_overlap_and_group_leakage(self):
        a=load_split(self.csv("a.csv","Comment,Label,user_id\nخوب بود,1,a\nبد بود,0,b\n"))
        b=load_split(self.csv("b.csv","Comment,Label,user_id\nخوب بود!,1,c\nضعیف است,0,d\n"))
        with self.assertRaisesRegex(ValueError,"comment overlap"): require_disjoint(a,b)
        c=load_split(self.csv("c.csv","Comment,Label,user_id\nبسیار خوب,1,c\nضعیف است,0,b\n"))
        with self.assertRaisesRegex(ValueError,"Grouping overlap"): require_disjoint(a,c)
    def test_invalid_labels_and_duplicates(self):
        for i,body in enumerate(("Comment,Label\nخوب,2\nبد,0\n",
                                 "Comment,Label\nخوب,1\nخوب!,0\n",
                                 "Comment,Label\nخوب,1\n,0\n")):
            with self.assertRaises(ValueError): load_split(self.csv(str(i)+".csv",body))
    def test_truncation_and_normalization(self):
        words=" ".join("واژه"+str(i) for i in range(80))
        self.assertEqual(len(model_texts([words],"words")[0].split()),60)
        self.assertEqual(model_texts([words],"subwords"),[words])
        self.assertEqual(normalize("ك ي"),"ک ی")
        self.assertEqual(dedup_key("خوب!"),dedup_key("خوب"))
    def test_oversampling_seeded_and_train_only(self):
        y=np.array([0,1,1,1]); idx=oversample_indices(y,2000)
        self.assertEqual(np.bincount(y[idx]).tolist(),[3,3])
        np.testing.assert_array_equal(idx,oversample_indices(y,2000))
    def test_aggregate_metrics(self):
        r=aggregate_metrics(np.array([0,0,1,1]),np.array([.1,.3,.8,.9]))
        self.assertEqual(r["accuracy"],1)
        self.assertEqual(r["confusion_matrix"],[[2,0],[0,2]])

if __name__=="__main__":unittest.main()
