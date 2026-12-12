import torch
from loopswap.core.objectives import auxiliary, jsd, substitute, output_kl


def test_union_and_gradient():
    z=torch.zeros(1,2,3,1,4,requires_grad=True)
    p=z.softmax(-1)
    assert torch.allclose(auxiliary(p,'tacc'),torch.tensor(4*(1-0.75**3)))
    q=torch.randn(1,2,3,1,4,requires_grad=True)
    auxiliary(q.softmax(-1),'tacc').backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum()>0


def test_jsd_and_kl():
    p=torch.tensor([0.3,0.7])
    assert jsd(p,p)==0
    assert output_kl(p,p)==0


def test_surgical_rank_preservation():
    z=torch.tensor([[1.,2.,3.,4.]])
    ids=torch.tensor([[3,2]])
    coalition=torch.tensor([[True,True,False,False]])
    assert substitute(z,ids,coalition,1).tolist()==[[3,1]]
    assert ids.tolist()==[[3,2]]


def test_active_gate_normalization_does_not_teach_unselected_logits():
    z=torch.tensor([[[[[3.,2.,1.,0.]]]]],requires_grad=True)
    p=z.softmax(-1)
    weights=p[...,:2]/p[...,:2].sum(-1,keepdim=True)
    weights[...,0].sum().backward(retain_graph=True)
    assert torch.allclose(z.grad[...,2:],torch.zeros_like(z.grad[...,2:]),atol=1e-7)
    z.grad.zero_()
    repeated=p.expand(1,1,3,1,4)
    auxiliary(repeated,'tacc').backward()
    assert (z.grad[...,2:].abs()>1e-5).all()


def test_substitution_never_duplicates_other_rank():
    z=torch.tensor([[1.,2.,3.,4.]])
    selected=torch.tensor([[3,2]])
    coalition=torch.tensor([[False,False,False,True]])
    assert torch.equal(substitute(z,selected,coalition,1),selected)


def test_remoe_compares_tokens_within_each_sequence():
    p=torch.tensor([[[[[.9,.1]]],[[[.9,.1]]]],[[[[.1,.9]]],[[[.1,.9]]]]])
    assert auxiliary(p,'remoe')==0
