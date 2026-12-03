import unittest
import numpy as np
import pandas as pd
from prime100 import targets,simulate,score

class Prime100Tests(unittest.TestCase):
    def test_causality_and_cash(self):
        p=pd.DataFrame(100*np.exp(np.cumsum(np.random.default_rng(42).normal(.001,.03,(450,2)),axis=0)),index=pd.date_range('2020-01-01',periods=450),columns=['BTC','ETH'])
        for n,w in targets(p).items():
            self.assertTrue((w.sum(axis=1)<=1+1e-10).all())
            self.assertTrue((w>=0).all().all())
            pd.testing.assert_frame_equal(w.iloc[:350],targets(p.iloc[:350])[n])
            x=simulate(p,w,p.index[200])
            self.assertTrue((x.cash>=-1e-7).all())
            self.assertTrue((x.equity>0).all())
            pd.testing.assert_frame_equal(x.loc[:p.index[349]],simulate(p.iloc[:350],w.iloc[:350],p.index[200]))
            self.assertLessEqual(score(n,x)['drawdown_pct'],0)
