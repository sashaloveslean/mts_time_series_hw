from common import *
from config5 import *
from torch.nn import functional as F

class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.slow = nn.Linear(LENGTH,H)
        self.fast = nn.Linear(LENGTH,H,bias=False)
        nn.init.constant_(self.slow.weight,1/LENGTH)
        nn.init.zeros_(self.slow.bias)
        nn.init.zeros_(self.fast.weight)

    def parts(self,x):
        k = WINDOW//2
        padded = F.pad(x[:,None,:],(k,k),mode='replicate')
        smooth = F.avg_pool1d(padded,WINDOW,stride=1).squeeze(1)
        return self.slow(smooth), self.fast(x-smooth)

    def forward(self,x):
        slow, fast = self.parts(x)
        return slow+fast if self.training else (slow+fast).clamp(min=0)

@torch.no_grad()
def predict_parts(model,hist):
    x,s = inputs(hist,LENGTH)
    a,b = model.parts(x)
    return dict(slow=(a*s).numpy(), fast=(b*s).numpy(),
                correction=(-(a+b)).clamp(min=0).mul(s).numpy(),
                forecast=(model(x)*s).numpy())

def errors(pred,train):
    scale = train.diff(7).abs().mean()
    assert (scale>0).all()
    rows = []
    for model in ['base50','forecast']:
        err = (pred.actual-pred[model]).abs()
        rows.append(pd.DataFrame(dict(sku=pred.sku,group=pred.group,model=model,
            step=pred.step,MAE=err,MASE=err/pred.sku.map(scale))))
    return pd.concat(rows,ignore_index=True)
