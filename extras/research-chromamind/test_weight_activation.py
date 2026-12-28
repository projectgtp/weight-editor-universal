#!/usr/bin/env python3
"""weight_activation synthetic proof: parity, patch identity,
dead channel, logit lens shape. Choto model, CPU halka."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _PKG)
_TINYAI = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR",
                         os.path.dirname(_PKG))
sys.path.insert(0, _TINYAI)
sys.path.insert(0, os.path.join(_TINYAI, "torch"))

import torch  # noqa: E402
from model_v2 import ChromaMindV2, ConfigV2  # noqa: E402
import weight_activation as WA  # noqa: E402

torch.manual_seed(7)
model = ChromaMindV2(ConfigV2(d_model=32, n_layer=2, n_head=4,
                              ctx=64, vocab=264, mlp=64))
model.eval()
ids = torch.randint(4, 260, (1, 12))

# 1. parity: capture forward == asol forward
diff = WA.parity_check(model, ids)
assert diff < 1e-4, diff
print("parity max diff", diff)

# 2. capture shape sob site
logits, cap = WA.forward_capture(model, ids)
assert logits.shape == (1, 12, 264)
assert cap["embed"].shape == (1, 12, 32)
for lc in cap["layers"]:
    assert lc["mlp_hidden"].shape == (1, 12, 64)
    assert lc["attn_w"].shape == (1, 4, 12, 12)
    # attention row sum = 1, future = 0 (causal)
    assert torch.allclose(lc["attn_w"].sum(-1),
                          torch.ones(1, 4, 12), atol=1e-5)
    assert float(lc["attn_w"][0, 0, 0, 1:].abs().max()) == 0.0
print("capture shapes + causal attention OK")

# 3. identity patch: nijer activation bosale logits same
patch = {(0, "residual_out"): cap["layers"][0]["residual_out"]}
logits2, _ = WA.forward_capture(model, ids, patch=patch)
assert float((logits - logits2).abs().max()) < 1e-5
# alada patch: logits bodlay
bad = {(0, "residual_out"):
       cap["layers"][0]["residual_out"] + 1.0}
logits3, _ = WA.forward_capture(model, ids, patch=bad)
assert float((logits - logits3).abs().max()) > 1e-3
print("patch identity + patch effect OK")

# 4. dead channel detection known matrix
mat = torch.randn(50, 8)
mat[:, 3] = 0.0
mat[:, 5] *= 1e-5
st = WA.site_stats(mat)
assert st["dead_channels"] == [3, 5], st["dead_channels"]
assert st["top_channels"][0]["channel"] not in (3, 5)
print("dead channel exact [3, 5]")

# 5. logit lens stage count = embed + layers, prob sane
class FakeTok:
    def decode_ids(self, ids_):
        return "".join(chr(i - 4) for i in ids_ if 4 <= i <= 259)

# encode() tokenizer chara byte path: vocab 264 model e mile
lens_ids = [1] + [b + 4 for b in b"chat:hi"] + [2]
logits4, cap4 = WA.forward_capture(
    model, torch.tensor([lens_ids]))
stages = [cap4["embed"]] + [lc["residual_out"]
                            for lc in cap4["layers"]]
for resid in stages:
    xf = WA._rms(resid, model.finalRmsw)
    lg = xf @ model.tokEmb.T + model.headb
    assert lg.shape == (1, len(lens_ids), 264)
# sesh stage lens == asol logits (final norm+head eki)
assert float((lg - logits4).abs().max()) < 1e-5
print("logit lens sesh stage == asol logits")

# 6. target_nll: perfect prediction e ~0, ulta hole boro
fake = torch.full((1, 4, 264), -20.0)
fake[0, :, 10] = 20.0
assert WA.target_nll(fake, [1, 10, 10, 10], 2) < 1e-3
assert WA.target_nll(fake, [1, 11, 11, 11], 2) > 10
print("target_nll OK")

print("ALL PASS")
