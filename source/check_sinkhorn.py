"""Check 20 normalization pairs against a float64 log-space reference."""
import torch
from wt import sinkhorn

torch.manual_seed(9)
logits = 12 * torch.randn(100, 4, 4)
logits[0] = 0
logits[0, :, 3] = torch.tensor([-40., -60., -60., -60.])
logits[1, :, 3] -= 180
ref = logits.double()
for _ in range(20):
    for axis in (-1, -2):
        ref -= torch.logsumexp(ref, dim=axis, keepdim=True)
out = sinkhorn(logits)
assert torch.isfinite(out).all()
torch.testing.assert_close(out.double(), ref.exp(), atol=1e-5, rtol=1e-5)
print("Max absolute error", float((out - ref.exp()).abs().max()))
