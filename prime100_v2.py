"""Simulation only; fixed rules, no authenticated exchange access."""
import numpy as np
import pandas as pd
from pathlib import Path
from prime100 import targets,score,CAPITAL
from research import candles,PORTFOLIOS
from engine import signals,NAMES

def models(p):
    t=targets(p); base=t['Momentum']
    bull=(p>p.rolling(200).mean())&(p.pct_change(90)>0)
    regime=base*bull
    strong=regime*(p.pct_change(30)>.10)*(p>p.rolling(55).max()*.95)
    reserve=(bull.sum(axis=1)/p.shape[1]).clip(0,1)
    cash=base.mul(reserve,axis=0)
    sig=dict(zip(NAMES,signals(p)))
    finalists={n:sum((sig[m] for m in PORTFOLIOS[n]))/len(PORTFOLIOS[n]) for n in ('PRIME 3 Growth','PRIME 5 Elite','PRIME 3 Risk Managed')}
    # Prior signal's exposure times today's return is a gross ranking proxy, not realized net P&L.
    proxy=pd.DataFrame({n:(w.shift(1)*p.pct_change()).sum(axis=1) for n,w in finalists.items()})
    ranks=(1+proxy).rolling(90).apply(np.prod,raw=True)
    choice=ranks.idxmax(axis=1)
    adaptive=sum(w.mul(choice.eq(n),axis=0) for n,w in finalists.items()).mul(reserve,axis=0)
    out={f'V1 Momentum {f}':(base,f) for f in ('daily','weekly','monthly')}
    for n,w in [('Regime',regime),('Strong entry',strong),('Cash reserve',cash),('Adaptive finalists',adaptive)]:
        for f in ('daily','weekly','monthly'): out[f'V2 {n} {f}']=(w,f)
    for n,w in finalists.items(): out[n+' pooled daily']=(w,'daily')
    return out

def execute(p,w,start,frequency,cost,capital=CAPITAL):
    prices=p.to_numpy(); weights=w.fillna(0).to_numpy()
    cash=float(capital); units=np.zeros(p.shape[1]); turnover=fees=0.; trades=0; rows=[]
    for i in range(1,len(p)):
        date=p.index[i]
        if date<pd.Timestamp(start): continue
        price=prices[i]; equity=cash+units@price
        scheduled=not rows or frequency=='daily' or (frequency=='weekly' and date.weekday()==0) or (frequency=='monthly' and date.day==1)
        if scheduled:
            target=weights[i-1]
            if not np.isfinite(target).all() or (target<0).any() or target.sum()>1+1e-9: raise ValueError('Invalid target')
            delta=equity*target-units*price
            sell=np.where(delta<=-1,np.minimum(-delta,units*price),0)
            units-=sell/price; cash+=sell.sum()*(1-cost)
            buy=np.where(delta>=1,delta,0)
            if buy.sum(): buy*=min(1,max(0,cash)/(buy.sum()*(1+cost)))
            buy=np.where(buy>=1,buy,0)
            units+=buy/price; cash-=buy.sum()*(1+cost)
            value=sell.sum()+buy.sum(); turnover+=value; fees+=value*cost
            trades+=np.count_nonzero(sell)+np.count_nonzero(buy)
        if cash < -1e-7 or (units< -1e-9).any(): raise ValueError('No leverage')
        rows.append((date,cash+units@price,cash,turnover,fees,trades))
    return pd.DataFrame(rows,columns=['date','equity','cash','turnover','fees','trades']).set_index('date')

def evaluate(p,start,cost):
    rows=[]
    for n,(w,f) in models(p).items():
        x=execute(p,w,start,f,cost)
        if x.empty: continue
        rows.append(dict(**score(n,x),fees=x.fees.iloc[-1],trades=x.trades.iloc[-1],turnover_multiple=x.turnover.iloc[-1]/x.equity.mean(),mean_cash_pct=100*(x.cash/x.equity).mean()))
    return rows

def main():
    end=pd.Timestamp.now(tz='UTC').normalize()
    p=pd.concat([candles(a,'2017-01-01',end) for a in ('BTC','ETH')],axis=1).dropna().sort_index()
    p=p.loc[:end.tz_localize(None)-pd.Timedelta(days=1)]
    if len(p)<2400 or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any() or not (p.index.to_series().diff().dropna()==pd.Timedelta(days=1)).all(): raise ValueError('Invalid history')
    dest=Path('reports100v2'); dest.mkdir(exist_ok=True)
    rows=[]
    for cost in (.0035,.007,.015):
        for year in range(2020,2026):
            stop=pd.Timestamp(f'{year}-12-31')
            if stop<=p.index[-1]:
                rows.extend(dict(year=year,cost_per_side=cost,**r) for r in evaluate(p.loc[:stop],f'{year}-01-01',cost))
    pd.DataFrame(rows).to_csv(dest/'annual.csv',index=False)
    rows=[]
    for cost in (.0035,.007,.015):
        rows.extend(dict(cost_per_side=cost,**r) for r in evaluate(p,p.index[-1]-pd.DateOffset(years=6),cost))
    pd.DataFrame(rows).to_csv(dest/'six_year.csv',index=False)
    rows=evaluate(p,'2026-12-04',.0035) if p.index[-1]>=pd.Timestamp('2026-12-04') else []
    pd.DataFrame(rows,columns=list(rows[0]) if rows else ['strategy','balance']).to_csv(dest/'prospective.csv',index=False)
    (dest/'protocol.txt').write_text('Frozen Dec 3 2026. Retrospective tests, prospective Dec 4. Pooled Classic target weights are not original independent sleeves. Adaptive selection uses trailing gross proxy, not net realized returns. Next close, $1 minimum, no leverage, taxes or market impact. Weekly/monthly hold until next scheduled execution, including exits. 100% CAGR is a research target only.')
if __name__=='__main__': main()
