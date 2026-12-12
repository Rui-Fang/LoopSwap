"""Differentiable objectives on [batch, sequence, pass, layer, expert]."""



def jsd(p, q):
    m=(p+q)*0.5
    return 0.5*((p*(p.clamp_min(1e-9).log()-m.clamp_min(1e-9).log())).sum(-1)
                +(q*(q.clamp_min(1e-9).log()-m.clamp_min(1e-9).log())).sum(-1))


def auxiliary(p, variant):
    if variant == 'tacc':
        return (1-(1-p).prod(dim=2)).sum(-1).mean()
    if variant == 'duomi':
        return jsd(p[:,:,1:],p[:,:,:-1]).sum(2).mean()
    if variant == 'remoe':
        return jsd(p[:,1:],p[:,:-1]).sum(1).mean()
    raise ValueError(variant)


def output_kl(teacher, student):
    t=teacher.float().log_softmax(-1)
    s=student.float().log_softmax(-1)
    return (t.exp()*(t-s)).sum(-1).mean()


def substitute(logits, selected, coalition, rank):
    selected=selected.clone()
    eligible=coalition.clone()
    eligible.scatter_(-1,selected[...,1-rank,None],False)
    replace=(~coalition.gather(-1,selected[...,rank,None]).squeeze(-1)) & eligible.any(-1)
    import torch
    candidate=logits.masked_fill(~eligible,-torch.inf).argmax(-1)
    selected[...,rank]=torch.where(replace,candidate,selected[...,rank])
    return selected
