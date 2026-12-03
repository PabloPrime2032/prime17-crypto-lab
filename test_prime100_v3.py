import unittest
import numpy as np
import pandas as pd
from prime100_v3 import configs,hybrid
class V3Tests(unittest.TestCase):
    def test_hybrid(self):
        p=pd.DataFrame(100*np.exp(np.cumsum(np.random.default_rng(3).normal(.001,.03,(420,2)),axis=0)),index=pd.date_range('2020-01-01',periods=420),columns=['BTC','ETH'])
        c=configs(p); short=configs(p.iloc[:380])
        self.assertEqual(len(c),56)
        for n,v in c.items():
            self.assertAlmostEqual(sum(v[1]),1)
            x=hybrid(p,v,p.index[300],.007)
            self.assertTrue((x.cash>=-1e-7).all())
            self.assertTrue((x.equity>0).all())
            self.assertTrue((x.turnover.diff().dropna()>=0).all())
            pd.testing.assert_frame_equal(x.iloc[:80],hybrid(p.iloc[:380],short[n],p.index[300],.007))
