import torch
from pytorch3d.ops import knn_points
from simple_knn._C import distCUDA2
from torch_cluster import knn
from torch_scatter import scatter_add
from lib_render.render_helper import render

assert torch.cuda.is_available()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
device = torch.device('cuda')
import cupy as cp
assert float(cp.arange(4, dtype=cp.float32).sum().get()) == 6.0
pts = torch.rand(16, 3, device=device)
assert torch.isfinite(distCUDA2(pts)).all()
assert knn(pts, pts, 1).shape == (2, 16)
assert scatter_add(torch.ones(4, device=device), torch.zeros(4, dtype=torch.long, device=device)).item() == 4
xyz = torch.tensor([[0., 0., 0.5], [.1, 0., 0.5]], device=device, requires_grad=True)
knn_points(xyz[None], xyz[None], K=1)
rotation = torch.eye(3, device=device).expand(2, 3, 3).contiguous()
scale = torch.full((2, 3), .05, device=device)
opacity = torch.full((2, 1), .8, device=device)
sh = torch.zeros((2, 3), device=device)
K = torch.tensor([[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]], device=device)
out = render((xyz, rotation, scale, opacity, sh), 64, 64, K, torch.eye(4, device=device))
assert out['rgb'].shape == (3, 64, 64)
assert torch.isfinite(out['rgb']).all()
out['rgb'].sum().backward()
torch.cuda.synchronize()
assert xyz.grad is not None and torch.isfinite(xyz.grad).all()
print('MoSca renderer: PASS')
