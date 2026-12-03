"""Fetch public daily candles from Coinbase; no authenticated API or orders."""
import json,time,urllib.request,urllib.parse
from pathlib import Path
import pandas as pd
from engine import run,metrics

def candles(asset,start,end):
    chunks=[]
    for a in pd.date_range(pd.to_datetime(start,utc=True),pd.to_datetime(end,utc=True),freq='250D'):
        b=min(a+pd.Timedelta(days=250),end)
        if b<=a: continue
        q=urllib.parse.urlencode(dict(start=a.isoformat(),end=b.isoformat(),granularity=86400))
        url=f'https://api.exchange.coinbase.com/products/{asset}-USD/candles?{q}'
        req=urllib.request.Request(url,headers={'User-Agent':'Prime17Research/1.0'})
        with urllib.request.urlopen(req,timeout=30) as response: rows=json.load(response)
        chunks.extend(rows); time.sleep(.35)
    f=pd.DataFrame(chunks,columns=['time','low','high','open','close','volume'])
    f.index=pd.to_datetime(f.time,unit='s',utc=True).dt.tz_localize(None)
    return f.close[~f.index.duplicated()].sort_index().rename(asset)

PORTFOLIOS = {
    'PRIME 3 Growth': ['Trend Rider','Profit Keeper','Rotator'],
    'PRIME 3 Risk Managed': ['Trend Rider','Commander','Risk Architect'],
    'PRIME 5 Elite': ['Trend Rider','Profit Keeper','Rotator','Commander','Sentinel'],
    'PRIME 7': ['Trend Rider','Profit Keeper','Rotator','Commander','Sentinel','Balancer','General'],
    'PRIME 7 Risk Managed': ['Trend Rider','Profit Keeper','Rotator','Commander','Sentinel','Risk Architect','General'],
    'PRIME 17': None,
    'Passive buy and hold': ['Patient Investor'],
}
def portfolio_results(p,start,capital=1700):
    from engine import NAMES
    cache={}
    combined={}
    for name,members in PORTFOLIOS.items():
        members=members or NAMES
        allocation=capital/len(members)
        if allocation not in cache:
            cache[allocation]=run(p,allocation,start=start)
        parts=[cache[allocation][m] for m in members]
        combined[name]=sum(parts[1:],parts[0].copy())
    return combined

def portfolio_metrics(p,start,capital=1700):
    results=portfolio_results(p,start,capital)
    t=metrics(results,capital)
    for i,row in t.iterrows():
        e=results[row.strategy].equity
        baseline=pd.concat([pd.Series([capital]),e.reset_index(drop=True)],ignore_index=True)
        t.loc[i,'drawdown_pct']=round((baseline/baseline.cummax()-1).min()*100,2)
    return t


def main():
    end=pd.Timestamp.now(tz='UTC').normalize()
    p=pd.concat([candles(a,'2017-01-01',end) for a in ('BTC','ETH')],axis=1).sort_index()
    p=p.loc[:end.tz_localize(None)-pd.Timedelta(days=1)].dropna()
    if len(p)<1825 or not (p.index.to_series().diff().dropna()==pd.Timedelta(days=1)).all(): raise ValueError('Insufficient or discontinuous common history')
    dest=Path('reports'); dest.mkdir(exist_ok=True)
    tables=[]
    for years in (1,3,5,6):
        start=p.index[-1]-pd.DateOffset(years=years)
        for cap in (100,10000):
            t=metrics(run(p,cap,start=start),cap); t['years']=years;t['capital']=cap;tables.append(t)
    report=pd.concat(tables,ignore_index=True)
    report.to_csv(dest/'historical.csv',index=False)
    comparisons=[]
    for years in (1,3,5,6):
        start=p.index[-1]-pd.DateOffset(years=years)
        t=portfolio_metrics(p,start)
        t['years']=years
        comparisons.append(t)
    comparison=pd.concat(comparisons,ignore_index=True)
    comparison.to_csv(dest/'portfolios.csv',index=False)
    prospective=portfolio_metrics(p,pd.Timestamp('2026-12-04'))
    prospective.to_csv(dest/'portfolio_paper.csv',index=False)
    # Fixed prospective start, replay deterministic daily paper ledger.
    start=pd.Timestamp('2026-12-04')
    live=metrics(run(p,100,start=start),100)
    live.to_csv(dest/'paper.csv',index=False)
    (dest/'index.html').write_text('<meta name="viewport" content="width=device-width, initial-scale=1"><title>PRIME 17</title><h1>PRIME 17 — simulation only</h1><p>Last complete UTC candle: '+str(p.index[-1].date())+'</p><h2>Prospective paper trading</h2>'+live.to_html(index=False,escape=True)+'<h2>Historical tests (exploratory)</h2>'+report.to_html(index=False,escape=True)+'<h2>Focused portfolios — retrospective selection</h2>'+comparison.to_html(index=False,escape=True)+'<h2>Focused portfolios — prospective</h2>'+prospective.to_html(index=False,escape=True),encoding='utf-8')
if __name__=='__main__': main()
