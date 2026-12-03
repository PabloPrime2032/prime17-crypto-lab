"""Simulation only. Frozen BTC/ETH rules; no exchange authentication."""
import numpy as np
import pandas as pd
from pathlib import Path
from research import candles, portfolio_results

CAPITAL=1700.
NAMES=['Momentum','Alpha','Breakout','Adaptive','Recovery']
def targets(p):
    m20=p.rolling(20).mean(); m100=p.rolling(100).mean()
    r30=p.pct_change(30); r90=p.pct_change(90)
    def winner(score,eligible):
        s=score.where(eligible)
        w=s.eq(s.max(axis=1),axis=0).astype(float)
        return w.div(w.sum(axis=1).clip(lower=1),axis=0)
    momentum=winner(r90,(p>m100)&(r30>0))
    alpha=winner(r30,(r30>0)&(r90>0))
    breakout=winner(r30,(p>=p.rolling(55).max()*.90)&(p>m20)&(r30>0))
    recovery=winner(r30,(p/p.rolling(180).max()<.85)&(p>m20)&(r30>0))
    adaptive=(momentum+alpha+breakout)/3
    return dict(zip(NAMES,[momentum,alpha,breakout,adaptive,recovery]))

def simulate(p,w,start,capital=CAPITAL,cost=.0035):
    cash=float(capital); units=np.zeros(p.shape[1]); rows=[]; turnover=0.
    prices=p.to_numpy(); weights=w.to_numpy()
    for i in range(1,len(p)):
        if p.index[i]<pd.Timestamp(start): continue
        price=prices[i]; equity=cash+units@price
        target=weights[i-1]
        if not np.isfinite(target).all() or (target<0).any() or target.sum()>1+1e-10: raise ValueError('Invalid weights')
        delta=equity*target-units*price
        sell=np.where(delta<=-1,np.minimum(-delta,units*price),0)
        units-=sell/price; cash+=sell.sum()*(1-cost); turnover+=sell.sum()
        buy=np.where(delta>=1,delta,0)
        if buy.sum(): buy*=min(1,cash/(buy.sum()*(1+cost)))
        buy=np.where(buy>=1,buy,0)
        units+=buy/price; cash-=buy.sum()*(1+cost); turnover+=buy.sum()
        if cash < -1e-7 or (units < -1e-9).any(): raise ValueError('Leverage prohibited')
        rows.append((p.index[i],cash+units@price,cash,turnover))
    return pd.DataFrame(rows,columns=['date','equity','cash','turnover']).set_index('date')

def score(name,x,capital=CAPITAL):
    e=pd.concat([pd.Series([capital]),x.equity.reset_index(drop=True)],ignore_index=True)
    r=e.pct_change().dropna(); years=len(x)/365.2425
    cagr=(e.iloc[-1]/capital)**(1/years)-1 if years else np.nan
    return dict(strategy=name,balance=e.iloc[-1],return_pct=100*(e.iloc[-1]/capital-1),cagr_pct=100*cagr,drawdown_pct=100*(e/e.cummax()-1).min(),sharpe=r.mean()/r.std()*np.sqrt(365) if r.std()>0 else np.nan,turnover=x.turnover.iloc[-1] if len(x) else 0,target_met=bool(cagr>=1) if years>=1 else False)

def compare(p,start,cost=.0035):
    t=targets(p)
    out={n:simulate(p,w,start,cost=cost) for n,w in t.items()}
    parts=[simulate(p,w,start,capital=CAPITAL/5,cost=cost) for w in t.values()]
    out['PRIME 100 ensemble']=sum(parts[1:],parts[0].copy())
    out.update(portfolio_results(p,start,fee=cost,slippage=0))
    return out

def main():
    end=pd.Timestamp.now(tz='UTC').normalize()
    p=pd.concat([candles(a,'2017-01-01',end) for a in ('BTC','ETH')],axis=1).dropna().sort_index()
    p=p.loc[:end.tz_localize(None)-pd.Timedelta(days=1)]
    if p.empty or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any() or not (p.index.to_series().diff().dropna()==pd.Timedelta(days=1)).all(): raise ValueError('Invalid history')
    dest=Path('reports100'); dest.mkdir(exist_ok=True)
    rows=[]
    # Retrospective chronological evaluation; rules designed in 2026, not blind holdout.
    for start in pd.date_range('2020-01-01','2025-01-01',freq='YS'):
        stop=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        if stop>p.index[-1]: continue
        for cost in (.0035,.007,.015):
            for name,x in compare(p.loc[:stop],start,cost).items():
                rows.append(dict(year=start.year,cost_per_side=cost,**score(name,x)))
    pd.DataFrame(rows).to_csv(dest/'annual_validation.csv',index=False)
    rows=[]
    for cost in (.0035,.007,.015):
        for name,x in compare(p,p.index[-1]-pd.DateOffset(years=6),cost).items():
            rows.append(dict(cost_per_side=cost,**score(name,x)))
    pd.DataFrame(rows).to_csv(dest/'six_year.csv',index=False)
    start=pd.Timestamp('2026-12-04')
    if p.index[-1]>=start:
        pd.DataFrame([score(n,x) for n,x in compare(p,start).items()]).to_csv(dest/'prospective.csv',index=False)
    else:
        pd.DataFrame(columns=['strategy','balance','return_pct']).to_csv(dest/'prospective.csv',index=False)
    (dest/'protocol.txt').write_text('Frozen rules from Dec 3 2026. Historical years are retrospective, not genuinely unseen. Prospective start Dec 4 2026. Target 100% CAGR, never a trading quota. BTC/ETH only, next close, spot only, no credentials. Breakout is a near-high trend rule; Alpha is relative momentum, not measured alpha. No taxes or market impact.')
if __name__=='__main__': main()
