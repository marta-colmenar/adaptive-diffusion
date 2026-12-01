"""Sanity check: forward_batched == DiffusionModelLoc.forward, and sampling throughput vs patient batch size."""
import sys, time
sys.path.insert(0, "/storage/homefs/mc21s017/adaptive-diffusion")
import torch, numpy as np
from policy_core import *

dev = torch.device("cuda")
model, L, mc = load_model("/storage/homefs/mc21s017/adaptive-diffusion/sequential_observed_bern_3vf.pth", "bern", 3, dev)
tensors, df, _ = load_split("bern", 3, "/storage/homefs/mc21s017/adaptive-diffusion/data_vf", "test")
b = [t[:8].to(dev) for t in tensors]
cv, ct, dtf, tgt = split_inputs(b, mc)
x = torch.randn(8, L, device=dev); ts = torch.full((8,), 20, device=dev, dtype=torch.long)
seen = torch.tensor([3, 17, 40, 5], device=dev)
with torch.no_grad():
    ref = model(x_t=x, v_hist=cv + [tgt[:, seen]], dt_hist=ct + [dtf], t_step=ts, dt_future=dtf,
                locs=[torch.arange(L, device=dev).float()] * 2 + [seen.float(), torch.arange(L, device=dev).float()])
    new = forward_batched(model, x, cv, ct, ts, dtf, tgt[:, seen], seen.unsqueeze(0).expand(8, -1))
    ref0 = model(x_t=x, v_hist=cv, dt_hist=ct, t_step=ts, dt_future=dtf, locs=[torch.arange(L, device=dev).float()] * 3)
    new0 = forward_batched(model, x, cv, ct, ts, dtf)
print("max abs diff seen:", (ref - new).abs().max().item(), " k=0:", (ref0 - new0).abs().max().item())
# per-sample different locs: sample i must equal shared-locs call on sample i alone
locs2 = torch.stack([torch.randperm(L, device=dev)[:6] for _ in range(8)])
with torch.no_grad():
    nb = forward_batched(model, x, cv, ct, ts, dtf, torch.gather(tgt, 1, locs2), locs2)
    d = max((model(x_t=x[i:i+1], v_hist=[v[i:i+1] for v in cv] + [tgt[i:i+1, locs2[i]]], dt_hist=[c[i:i+1] for c in ct] + [dtf[i:i+1]],
                   t_step=ts[i:i+1], dt_future=dtf[i:i+1], locs=[torch.arange(L, device=dev).float()] * 2 + [locs2[i].float(), torch.arange(L, device=dev).float()]) - nb[i:i+1]).abs().max().item() for i in range(8))
print("per-sample locs max diff:", d)

sched = Schedule(52, dev)
for B in (1, 16, 32, 64):
    bb = [t[:B].to(dev) for t in tensors]
    cv, ct, dtf, tgt = split_inputs(bb, mc)
    sl = torch.stack([torch.randperm(L, device=dev)[:30] for _ in range(B)])
    sample_conditional(model, sched, cv, ct, dtf, tgt, sl, 100, 100)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(3):
        sample_conditional(model, sched, cv, ct, dtf, tgt, sl, 100, 100)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 3
    print(f"B={B:3d}: {dt*1e3:.0f} ms per call, {dt/B*1e3:.1f} ms/patient/step -> full test 2500x60 steps: {dt/B*2500*60/3600:.2f} h")
print("mem GB", torch.cuda.max_memory_allocated() / 1e9)
