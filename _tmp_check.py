from pathlib import Path
import pandas as pd
from config import FULL_UNIVERSE
rows=[]; ok=0; missing_max=[]
for t in FULL_UNIVERSE:
    p=Path('.cache/price')/f'{t}.parquet'
    if not p.exists(): continue
    df=pd.read_parquet(p); df.index=pd.to_datetime(df.index)
    rows.append((t, df.index.min().date(), df.index.max().date(), len(df)))
    if df.index.max() >= pd.Timestamp('2026-04-25'): ok+=1
    else: missing_max.append((t, df.index.max().date()))
for r in rows[:10]: print(r)
print(f'TOTAL: {len(rows)} parquets')
print(f'OK with max>=2026-04-25: {ok}')
print(f'too-old max (first 10): {missing_max[:10]}')
