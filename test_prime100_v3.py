import unittest
import numpy as np
import pandas as pd
from prime100_v3 import configs,hybrid,sleeve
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

    def test_target_regressions(self):
        p=pd.DataFrame({'BTC':[97.,101.,103.,107.,109.,113.,127.,131.,137.,139.], 'ETH':[31.,37.,41.,43.,47.,53.,59.,61.,67.,71.]},index=pd.date_range('2020-01-01',periods=10))
        w=pd.DataFrame({'BTC':[1.,1.,1.,1.,1.,1.,0.,0.,0.,0.],'ETH':[0.,0.,0.,0.,0.,0.,1.,1.,1.,1.]},index=p.index)
        for day in range(7):
            x=sleeve(p,w,p.index[1],1700/3,.007,day,0,False)
            self.assertTrue((x.cash>=0).all())
            self.assertTrue((x.equity>0).all())
        missing=w.copy(); missing.iloc[0]=np.nan
        x=sleeve(p,missing,p.index[1],1700/3,.007,0,0,False)
        self.assertAlmostEqual(x.cash.iloc[0],1700/3)
        for invalid in ([1.1,0.],[-.1,.5],[np.inf,0.]):
            bad=w.copy(); bad.iloc[0]=invalid
            with self.assertRaisesRegex(ValueError,'Invalid target'):
                sleeve(p,bad,p.index[1],1700/3,.007,0,0,False)
