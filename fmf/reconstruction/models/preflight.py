"""Check the Mamba-2 kernel against its independent reference on an allocated GPU."""
import torch
from fmf.reconstruction.models.mamba2 import official_scan, Mamba2Mixer


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Run preflight inside a GPU allocation')
    official_scan()
    from mamba_ssm.modules.mamba2_simple import Mamba2Simple
    torch.manual_seed(7)
    reference=Mamba2Mixer(256,d_state=64,headdim=64,chunk_size=32,backend='torch').cuda()
    fused=Mamba2Simple(d_model=256,d_state=64,headdim=64,chunk_size=32,use_mem_eff_path=False).cuda()
    fused.load_state_dict(reference.state_dict(),strict=True)
    print(f'Mamba-2 GPU preflight: {torch.cuda.get_device_name()}',flush=True)
    for length in (1,67,200):
        print(f'Checking length={length} (first run compiles Triton kernels)',flush=True)
        x=torch.randn(2,length,256,device='cuda',requires_grad=True)
        expected=fused(x);actual=reference(x)
        torch.testing.assert_close(actual,expected,atol=5e-4,rtol=5e-3)
        g0=torch.autograd.grad(expected.square().mean(),x,retain_graph=True)[0]
        g1=torch.autograd.grad(actual.square().mean(),x)[0]
        torch.testing.assert_close(g0,g1,atol=1e-5,rtol=1e-2)
        reference.backend='triton'
        with torch.autocast('cuda',torch.bfloat16):
            out=reference(x)
        assert torch.isfinite(out).all()
        out.square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in reference.parameters())
        reference.zero_grad();reference.backend='torch'
        print(f'Passed official Mamba-2 parity and BF16 backward: length={length}',flush=True)


if __name__=='__main__':main()
