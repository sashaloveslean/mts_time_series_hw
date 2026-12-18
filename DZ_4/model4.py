from common import *

class QuantileGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1,HIDDEN,batch_first=True)
        self.head = nn.Linear(HIDDEN,H*3)

    def forward(self,x):
        _, hidden = self.gru(x.unsqueeze(-1))
        out = self.head(hidden[-1]).reshape(-1,H,3)
        return torch.sort(torch.relu(out),dim=-1).values

def pinball(pred,y):
    err = y.unsqueeze(-1)-pred
    q = pred.new_tensor(QUANTILES)
    return torch.maximum(q*err,(q-1)*err).mean()

def train_gru(y):
    log = {}
    best = float('inf')
    for length in CONTEXTS:
        torch.manual_seed(SEED)
        model = QuantileGRU()
        scores = fit(model,y,length,pinball)
        log[length] = scores
        if min(scores)<best:
            chosen, context, best = model, length, min(scores)
    return chosen, context, pd.DataFrame(log,index=range(1,EPOCHS+1))

@torch.no_grad()
def predict_gru(model,hist,length):
    x,s = inputs(hist,length)
    pred = (model(x)*s.unsqueeze(-1)).numpy()
    return {f'gru{q}':pred[:,:,j] for j,q in enumerate([10,50,90])}

def metrics(df):
    rows = []
    for group, part in [('все',df),*df.groupby('group')]:
        for model in ['base','gru']:
            y = part.actual
            low,mid,high = [part[model+str(q)] for q in [10,50,90]]
            assert ((low<=mid)&(mid<=high)).all()
            row = dict(group=group,model=model,MAE=(y-mid).abs().mean())
            for q,pred in zip(QUANTILES,[low,mid,high]):
                e = y-pred
                row[f'loss{int(q*100)}'] = np.maximum(q*e,(q-1)*e).mean()
            row['coverage'] = y.between(low,high).mean()
            row['width'] = (high-low).mean()
            rows.append(row)
    return pd.DataFrame(rows)
