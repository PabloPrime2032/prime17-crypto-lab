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
    # Fixed prospective start, replay deterministic daily paper ledger.
    start=pd.Timestamp('2026-12-04')
    live=metrics(run(p,100,start=start),100)
    live.to_csv(dest/'paper.csv',index=False)
    (dest/'index.html').write_text('<meta name="viewport" content="width=device-width, initial-scale=1"><title>PRIME 17</title><h1>PRIME 17 — simulation only</h1><p>Last complete UTC candle: '+str(p.index[-1].date())+'</p><h2>Prospective paper trading</h2>'+live.to_html(index=False,escape=True)+'<h2>Historical tests (exploratory)</h2>'+report.to_html(index=False,escape=True),encoding='utf-8')
if __name__=='__main__': main()
