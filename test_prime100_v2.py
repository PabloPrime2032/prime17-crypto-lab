import unittest
import numpy as np
import pandas as pd
from prime100_v2 import models,execute
class V2Tests(unittest.TestCase):
    def test_prefix_and_costs(self):
        p=pd.DataFrame(100*np.exp(np.cumsum(np.random.default_rng(7).normal(.001,.03,(500,2)),axis=0)),index=pd.date_range('2020-01-01',periods=500),columns=['BTC','ETH'])
        short=models(p.iloc[:400])
        for n,(w,f) in models(p).items():
            pd.testing.assert_frame_equal(w.iloc[:400],short[n][0])
            self.assertTrue((w.sum(axis=1)<=1+1e-9).all())
            self.assertTrue((w>=0).all().all())
            x=execute(p,w,p.index[250],f,.007)
            self.assertTrue((x.cash>=-1e-7).all())
            self.assertTrue((x.equity>0).all())
            np.testing.assert_allclose(x.fees,x.turnover*.007)
            pd.testing.assert_frame_equal(x.iloc[:150],execute(p.iloc[:400],short[n][0],p.index[250],f,.007))
