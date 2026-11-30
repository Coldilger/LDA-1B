"""Does the DINOv3 processor treat channels-last tensors (video_gen's input)
like channels-first ones (predict_action's input)? CPU, the checkpoint's own
processor; the negative control swaps height and width, which must differ."""
import pathlib, torch
from transformers import AutoImageProcessor
root = pathlib.Path(__file__).resolve().parents[3] / "pretrained" / "dinov3-vits16-pretrain-lvd1689m"
proc = AutoImageProcessor.from_pretrained(str(root)); print(type(proc).__name__)
torch.manual_seed(0)
x = (torch.rand(2, 224, 224, 3) * 255).to(torch.float32)
f = lambda t: torch.stack(proc(t)["pixel_values"], dim=0) if isinstance(proc(t)["pixel_values"], list) else proc(t)["pixel_values"]
a, b = f(x), f(x.permute(0, 3, 1, 2))
print("shapes", tuple(a.shape), tuple(b.shape), "max |HWC - CHW|", float((a - b).abs().max()))
c = f(x.permute(0, 2, 1, 3))
print("negative control (H,W swapped) max diff", float((a - c).abs().max()))
