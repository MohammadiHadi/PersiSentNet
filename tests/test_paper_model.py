"""Synthetic-only tests; actual benchmark content is never used to fit a model."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
except ModuleNotFoundError as e:
    if e.name != "tensorflow": raise
    raise unittest.SkipTest("Install a TensorFlow requirements file to run model tests.")
from persisent.paper_model import Config,build_paper_model,MaskedLocalMax,MaskedGlobalMax

def weights():
    w=np.zeros((25,8),np.float32)
    w[1:]=np.random.default_rng(42).normal(size=(24,8))
    return w

class PaperModelTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.config=replace(Config(),noise_std=0,dropout=0)

    def test_architecture_and_padding_invariance(self):
        m=build_paper_model(weights(),self.config)
        self.assertFalse(m.get_layer("bpemb").trainable)
        self.assertEqual(m.get_layer("bigru").forward_layer.units,32)
        self.assertEqual(m.get_layer("conv1").kernel_size,(4,))
        self.assertEqual(m.get_layer("conv2").filters,64)
        self.assertEqual(m.get_layer("dense").units,128)
        for ids in [[1],[1,2],[1,2,3],[1,2,3,4]]:
            a=m(np.array([ids],np.int32),training=False).numpy()
            b=m(np.array([ids+[0]*(60-len(ids))],np.int32),training=False).numpy()
            np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
        self.assertTrue(np.isfinite(m(np.zeros((2,60),np.int32),training=False).numpy()).all())

    def test_masked_pool_negative_and_empty(self):
        x=tf.constant([[[-2.],[-3.],[99.],[99.]], [[1.],[2.],[3.],[4.]]])
        mask=tf.constant([[True,True,False,False],[False,False,False,False]])
        y,v=MaskedLocalMax(2)([x,mask])
        np.testing.assert_array_equal(y.numpy(), [[[-2.],[0.]],[[0.],[0.]]])
        np.testing.assert_array_equal(v.numpy(), [[True,False],[False,False]])
        np.testing.assert_array_equal(MaskedGlobalMax()([x,mask]).numpy(),[[-2.],[0.]])

    def test_padding_excluded_from_batchnorm_statistics(self):
        a=build_paper_model(weights(),self.config)
        b=build_paper_model(weights(),self.config)
        b.set_weights(a.get_weights())
        short=np.array([[1,2,3],[4,5,0]],np.int32)
        padded=np.pad(short,((0,0),(0,57)))
        a(short,training=True); b(padded,training=True)
        for name in ("bn1","bn2"):
            for v,w in zip(a.get_layer(name).get_weights()[2:],b.get_layer(name).get_weights()[2:]):
                np.testing.assert_allclose(v,w,atol=2e-6,rtol=1e-5)

    def test_train_soft_and_reload(self):
        m=build_paper_model(weights(),self.config)
        x=np.array([[1,2,0,0],[3,4,5,0]],np.int32)
        y=np.array([1,0],np.float32)
        self.assertTrue(np.isfinite(m.train_on_batch(x,y)).all())
        before=m(x,training=False).numpy()
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"test.keras"
            m.save(path)
            recovered=keras.models.load_model(path,safe_mode=True,compile=False)
            np.testing.assert_allclose(before,recovered(x,training=False).numpy(),atol=1e-7)

if __name__=="__main__":
    unittest.main()
