import unittest
import numpy as np
import pandas as pd
from engine import run, metrics, NAMES

class EngineTests(unittest.TestCase):
    def test_portfolios(self):
        rng=np.random.default_rng(17)
        p=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(.001,.03,(420,2)),axis=0)),index=pd.date_range('2020-01-01',periods=420),columns=['BTC','ETH'])
        for capital in (100,10000):
            result=run(p,capital)
            self.assertEqual(list(result),NAMES)
            for x in result.values():
                self.assertTrue((x.cash>=-1e-7).all())
                self.assertTrue((x.equity>0).all())
            self.assertTrue((result['Treasury'].equity==capital).all())
            self.assertEqual(len(metrics(result,capital)),17)
        a=run(p.iloc[:350]); b=run(p)
        for n in NAMES: pd.testing.assert_frame_equal(a[n],b[n].iloc[:349])
    def test_invalid(self):
        p=pd.DataFrame({'BTC':[1,0],'ETH':[1,2]},index=pd.date_range('2020-01-01',periods=2))
        with self.assertRaises(ValueError): run(p)
if __name__=='__main__': unittest.main()
