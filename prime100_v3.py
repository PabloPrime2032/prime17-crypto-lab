"""Simulation only. No authenticated exchange access."""
import numpy as np
import pandas as pd
from pathlib import Path
from prime100 import CAPITAL,score
from prime100_v2 import models,execute
from research import candles,portfolio_results

def configs(p):
    m=models(p)
    w=[m[n][0] for n in ('V2 Regime weekly','V2 Cash reserve weekly','V2 Adaptive finalists weekly')]
    out={}
    for label,a in [('equal',(1/3,1/3,1/3)),('35-35-30',(.35,.35,.30))]:
        for day in range(7):
            for band,defense in [(0,False),(.05,False),(0,True),(.05,True)]:
                name=f'Christmas {label} day{day} band{band} defense{int(defense)}'
                out[name]=(w,a,day,band,defense)
    return out

def sleeve(p,w,start,capital,cost,day,band,defense):
    prices=p.to_numpy(); weights=w.fillna(0).to_numpy()
    risk=(p<p.rolling(50).mean()).to_numpy()
    cash=float(capital); units=np.zeros(p.shape[1]); turnover=0.; rows=[]
    for i in range(1,len(p)):
        d=p.index[i]
        if d<pd.Timestamp(start): continue
        price=prices[i]; equity=cash+units@price
        current=np.maximum(units,0)*price/equity
        # Only correct roundoff within the existing accounting tolerance.
        if cash< -1e-7 or (units< -1e-9).any(): raise ValueError('No leverage')
        if current.sum()>1 and cash<0 and cash>=-1e-7: current=current/current.sum()
        scheduled=not rows or d.weekday()==day
        target=weights[i-1].copy() if scheduled else current.copy()
        if defense: target=np.where(risk[i-1],0,target)
        if not np.isfinite(target).all() or (target<0).any() or target.sum()>1+1e-9: raise ValueError('Invalid target')
        delta=(target-current)*equity
        delta=np.where((abs(target-current)>=band)|((target==0)&(current>0)),delta,0)
        sell=np.where(delta<=-1,np.minimum(-delta,units*price),0)
        units-=sell/price; cash+=sell.sum()*(1-cost)
        units=np.where((units<0)&(units>=-1e-9),0,units)
        buy=np.where(delta>=1,delta,0)
        if buy.sum(): buy*=min(1,max(0,cash)/(buy.sum()*(1+cost)))
        buy=np.where(buy>=1,buy,0)
        units+=buy/price; cash-=buy.sum()*(1+cost)
        if -1e-7<=cash<0: cash=0.
        turnover+=sell.sum()+buy.sum()
        if cash< -1e-7 or (units< -1e-9).any(): raise ValueError('No leverage')
        rows.append((d,cash+units@price,cash,turnover))
    return pd.DataFrame(rows,columns=['date','equity','cash','turnover']).set_index('date')

def hybrid(p,c,start,cost,capital=CAPITAL):
    w,a,day,band,defense=c
    parts=[sleeve(p,s,start,capital*f,cost,day,band,defense) for s,f in zip(w,a)]
    return sum(parts[1:],parts[0].copy())

def metrics(name,x,cost,capital=CAPITAL):
    return dict(**score(name,x,capital),cost_per_side=cost,fees=x.turnover.iloc[-1]*cost,turnover_multiple=x.turnover.iloc[-1]/x.equity.mean())

def main():
    end=pd.Timestamp.now(tz='UTC').normalize()
    p=pd.concat([candles(a,'2017-01-01',end) for a in ('BTC','ETH')],axis=1).dropna().sort_index()
    p=p.loc[:end.tz_localize(None)-pd.Timedelta(days=1)]
    if len(p)<2400 or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any() or not (p.index.to_series().diff().dropna()==pd.Timedelta(days=1)).all(): raise ValueError('Invalid history')
    dest=Path('reports100v3'); dest.mkdir(exist_ok=True)
    c=configs(p); rows=[]
    start=p.index[-1]-pd.DateOffset(years=6)
    for cost in (.0035,.007,.015):
        for n,v in c.items(): rows.append(metrics(n,hybrid(p,v,start,cost),cost))
        for n,(w,f) in models(p).items(): rows.append(metrics(n,execute(p,w,start,f,cost),cost))
        for n,x in portfolio_results(p,start,fee=cost,slippage=0).items(): rows.append(metrics(n,x,cost))
    pd.DataFrame(rows).to_csv(dest/'six_year.csv',index=False)
    rows=[]; walk=[]; capital=CAPITAL; curves=[]
    # Frozen candidate set; annual selection uses only preceding two years, baseline net Sharpe.
    for year in range(2020,2027):
        start=pd.Timestamp(f'{year}-01-01'); stop=min(pd.Timestamp(f'{year}-12-31'),p.index[-1])
        if stop<start: continue
        train=p.loc[:start-pd.Timedelta(days=1)]; test=p.loc[:stop]
        tc=configs(train); vc=configs(test)
        scores={n:score(n,hybrid(train,v,start-pd.DateOffset(years=2),.0035))['sharpe'] for n,v in tc.items()}
        best=max(scores,key=lambda n: scores[n] if np.isfinite(scores[n]) else -np.inf)
        for n,v in vc.items(): rows.append(dict(year=year,**metrics(n,hybrid(test,v,start,.0035),.0035)))
        x=hybrid(test,vc[best],start,.0035,capital)
        before=capital
        liquidation=(x.equity.iloc[-1]-x.cash.iloc[-1])*.0035
        capital=float(x.equity.iloc[-1]-liquidation)
        x.loc[x.index[-1],'equity']=capital
        curves.append(x.equity)
        walk.append(dict(year=year,selected=best,training_sharpe=scores[best],starting=before,ending=capital,return_pct=100*(capital/before-1)))
    pd.DataFrame(rows).to_csv(dest/'annual.csv',index=False)
    pd.DataFrame(walk).to_csv(dest/'walk_forward.csv',index=False)
    if curves:
        e=pd.concat(curves); e.to_csv(dest/'walk_forward_equity.csv')
        pd.DataFrame([score('Walk forward',pd.DataFrame({'equity':e,'turnover':0}))]).drop(columns='turnover').to_csv(dest/'walk_forward_summary.csv',index=False)
    start=pd.Timestamp('2026-12-04')
    rows=[metrics(n,hybrid(p,v,start,.0035),.0035) for n,v in c.items()] if p.index[-1]>=start else []
    pd.DataFrame(rows,columns=list(rows[0]) if rows else ['strategy','balance']).to_csv(dest/'prospective.csv',index=False)
    (dest/'protocol.txt').write_text('56 frozen hybrid configurations, independent sleeves without cross-rebalancing. Day 0 Monday. Band 0.05 means five percentage points, zero-target exits exempt. Defense sells below 50-day mean using previous close, reentry only scheduled. Walk-forward ranks prior two years net Sharpe, charges liquidation at annual boundaries including final partial year. Historical selection is retrospective, not blind. Prospective Dec 4 2026. No real money, leverage, taxes or market impact.')
if __name__=='__main__': main()
