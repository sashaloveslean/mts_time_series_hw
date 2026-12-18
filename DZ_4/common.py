from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from config import *

def panel():
    file = Path(__file__).with_name('daily.csv.gz')
    if not file.exists():
        from prepare import prepare
        prepare()
    df = pd.read_csv(file, parse_dates=['date'], dtype={'StockCode':str})
    y = df.pivot(index='date', columns='StockCode', values='Quantity')
    y = y.reindex(pd.date_range('2010-12-01','2011-12-08')).fillna(0)
    active = (y.loc[:TRAIN_END] > 0).sum()
    active = active[active >= MIN_DAYS]
    group = pd.cut(active, [9,29,99,400], labels=['редкие','средние','частые'])
    return y[active.index], group

def baseline(hist):
    # Строки в каждом блоке идут с того же дня недели, что и прогноз.
    weeks = hist.iloc[-7*WEEKS:].to_numpy().reshape(WEEKS,7,-1)
    q = np.quantile(weeks, QUANTILES, axis=0)
    return np.tile(q.transpose(2,1,0), (1,H//7,1))

def inputs(y, length):
    x = torch.tensor(y.iloc[-length:].to_numpy().T, dtype=torch.float32)
    scale = x.mean(1,keepdim=True).clamp(min=1)
    return x/scale, scale

def fit(model, y, length, loss, epochs=EPOCHS, lr=LR):
    train = y.loc[:TRAIN_END]
    val = y.loc[TRAIN_END:VAL_END].iloc[1:]
    assert len(val)==H
    # Для каждого старта беру весь набор товаров. Цели целиком лежат в train.
    X, Y = [], []
    for t in range(len(train)-H, length-1, -7):
        x, scale = inputs(train.iloc[:t],length)
        future = torch.tensor(train.iloc[t:t+H].to_numpy().T,dtype=torch.float32)
        X.append(x)
        Y.append(future/scale)
    data = torch.utils.data.TensorDataset(torch.cat(X),torch.cat(Y))
    batches = torch.utils.data.DataLoader(data,batch_size=BATCH,shuffle=True)
    opt = torch.optim.Adam(model.parameters(),lr=lr)
    xv, sv = inputs(train,length)
    target = torch.tensor(val.to_numpy().T,dtype=torch.float32)
    scores = []
    best = float('inf')
    for epoch in range(1,epochs+1):
        model.train()
        for x, target_batch in batches:
            opt.zero_grad()
            error = loss(model(x),target_batch)
            error.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(xv)
            pred = pred * (sv.unsqueeze(-1) if pred.ndim==3 else sv)
            score = loss(pred,target).item()
        scores.append(score)
        if score < best:
            best = score
            weights = {k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    return scores

def evaluate(y, group, predict):
    rows = []
    t0 = y.index.get_loc(VAL_END)+1
    for t in range(t0,len(y)-H+1,H):
        hist, future = y.iloc[:t], y.iloc[t:t+H]
        b = baseline(hist)
        frame = pd.DataFrame(dict(sku=np.repeat(y.columns,H),
            group=np.repeat(group.to_numpy(),H), origin=hist.index[-1],
            date=np.tile(future.index,len(group)), step=np.tile(np.arange(1,H+1),len(group)),
            actual=future.to_numpy().T.ravel()))
        for j,q in enumerate([10,50,90]):
            frame[f'base{q}'] = b[:,:,j].ravel()
        for key, values in predict(hist).items():
            frame[key] = values.ravel()
        rows.append(frame)
    result = pd.concat(rows,ignore_index=True)
    assert len(result)==3*H*len(group) and not result.isna().any().any()
    assert not result.duplicated(['sku','date']).any()
    return result

def examples(y,group):
    # По одному товару из каждой группы. Для двух групп беру самый активный.
    active = (y.loc[:TRAIN_END]>0).sum()
    return [active[group==g].idxmax() for g in ['редкие','средние']] + ['85099B']
