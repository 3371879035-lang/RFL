"""No extra parameters. Current model selects both competitors before reading the label."""
def top_error(values, truth, mask=None):
    priority=values if mask is None else values.masked_fill(~mask, float('-inf'))
    ids=priority.topk(2,dim=-1).indices
    error=values.gather(-1,ids)-truth.gather(-1,ids)
    return (error[...,0]-error[...,1]).square().mean()

def anchor_error(net,truth):
    # rows start with O, plus B/AB; A has exactly zero relative gain.
    q=net.argmax(-1,keepdim=True)
    incumbent=(net.gather(-1,q)-truth.gather(-1,q)).square().mean()
    return 0.5*(incumbent+top_error(net,truth))
