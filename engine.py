"""PRIME 17 daily target-weight research engine. Simulation only."""
import numpy as np
import pandas as pd

NAMES = ["Trend Rider","Contrarian","Grid Master","Patient Investor","Commander","Breakout Hunter","Guardian","Phoenix","Rotator","Volatility Hunter","Accumulator","General","Balancer","Risk Architect","Sentinel","Profit Keeper","Treasury"]

def signals(p):
    r=p.pct_change()
    m20=p.rolling(20).mean()
    m50=p.rolling(50).mean()
    m200=p.rolling(200).mean()
    vol=r.rolling(20).std()*np.sqrt(365)
    z=(p-m20)/p.rolling(20).std().replace(0,np.nan)
    mom=p.pct_change(30)
    dd=p/p.rolling(90).max()-1
    trend=(m20>m50).astype(float)*.5
    contr=(z<-1).astype(float)*.5
    grid=((1-z.clip(-2,2)/2)/2).fillna(0)*.5
    hold=p.notna().astype(float)*.5
    breakout=(p>p.rolling(20).max().shift()).astype(float)*.5
    guardian=((p>m200)&(dd>-.15)).astype(float)*.5
    phoenix=((dd<-.2)&(p>m20)&(mom>0)).astype(float)*.5
    rot=mom.eq(mom.max(axis=1),axis=0).astype(float)*(mom>0)
    rot=rot.div(rot.sum(axis=1).clip(lower=1),axis=0)
    squeeze=((vol.shift()<vol.rolling(60).median().shift())&(p>p.rolling(10).max().shift())).astype(float)*.5
    risk=(.35/vol.replace(0,np.nan)).clip(0,1).fillna(0)*trend
    sentinel=(p>m200).astype(float)*.5
    profit=((p>m50)&(p>p.rolling(30).max()*.85)).astype(float)*.5
    commander=trend.where(p>m200,guardian).where(vol<.8,guardian)
    general=(trend+contr+guardian+rot+risk)/5
    return [trend,contr,grid,hold,commander,breakout,guardian,phoenix,rot,squeeze,None,general,hold,risk,sentinel,profit,hold*0]

def run(data, capital=100, fee=.0025, slippage=.001, minimum=1, start=None):
    p=data[['BTC','ETH']].astype(float)
    if not p.index.is_monotonic_increasing or p.index.has_duplicates or p.isna().any().any() or (p<=0).any().any(): raise ValueError('Invalid prices')
    targets=signals(p)
    out={}
    for k,name in enumerate(NAMES):
        cash=float(capital); units=np.zeros(2); rows=[]; spent=0.; turnover=0.
        for i in range(1,len(p)):
            if start is not None and p.index[i]<pd.Timestamp(start): continue
            price=p.iloc[i].to_numpy()
            equity=cash+units@price
            if k==10:
                # Fixed reserve DCA, 52 weekly installments, no new capital.
                desired=units*price
                if len(rows)%(7*max(1,int(np.ceil(2*minimum*(1+fee+slippage)/(capital/52)))))==0 and spent<capital:
                    amount=min(capital/52*max(1,int(np.ceil(2*minimum*(1+fee+slippage)/(capital/52)))),capital-spent,cash/(1+fee+slippage))
                    desired=desired+amount/2
                    if amount/2>=minimum: spent+=amount
            elif k==3 and rows:
                desired=units*price
            elif k==12 and rows and len(rows)%30:
                desired=units*price
            else:
                w=targets[k].iloc[i-1].fillna(0).to_numpy()
                desired=equity*w
            delta=desired-units*price
            for j in range(2):
                if delta[j]<-minimum:
                    value=min(-delta[j],units[j]*price[j]); units[j]-=value/price[j]; cash+=value*(1-fee-slippage); turnover+=value
            buys=np.where(delta>=minimum,delta,0)
            scale=min(1,cash/(buys.sum()*(1+fee+slippage))) if buys.sum()>0 else 0
            for j,value in enumerate(buys*scale):
                if value>=minimum:
                    units[j]+=value/price[j]; cash-=value*(1+fee+slippage); turnover+=value
            rows.append((p.index[i],cash+units@price,cash,turnover))
        out[name]=pd.DataFrame(rows,columns=['date','equity','cash','turnover']).set_index('date')
    return out

def metrics(results,capital):
    rows=[]
    for name,x in results.items():
        if x.empty: continue
        e=x.equity; r=e.pct_change().dropna(); sd=r.std()
        rows.append(dict(strategy=name,balance=round(e.iloc[-1],2),return_pct=round((e.iloc[-1]/capital-1)*100,2),drawdown_pct=round((e/e.cummax()-1).min()*100,2),sharpe=round(r.mean()/sd*np.sqrt(365),3) if sd>0 else None,turnover=round(x.turnover.iloc[-1],2)))
    return pd.DataFrame(rows)
