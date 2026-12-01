# Usage: python make_amd_encoder.py <folder with encoder-model.onnx(.data) from istupakov/parakeet-tdt-0.6b-v3-onnx@8f23f0c> encoder-model.amd-npu.onnx
# Needs: onnx, onnxruntime, numpy. Prints the sha256 that vitis.rs pins.
"""Make the AMD Ryzen AI NPU encoder graph for Meetily (AMD's Parakeet-TDT recipe):
- fold the 24 depthwise-conv Pad ops into their Conv (VAIML rejects standalone zero padding),
- fix the input shapes to Meetily's 30 s window: audio_signal [1,128,2992], length [1].
Weights stay in the original encoder-model.onnx.data (offsets unchanged), so only this ~40 MB
graph file is new. Verified against the original on the CPU before saving."""
import sys, os, hashlib, json
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper

src_dir, out_name = sys.argv[1], sys.argv[2]
src = os.path.join(src_dir, "encoder-model.onnx")
m = onnx.load(src, load_external_data=False)
inits = {t.name: t for t in m.graph.initializer}
consts = {n.output[0]: n for n in m.graph.node if n.op_type == "Constant"}
def const_value(name):
    if name in inits:
        t = inits[name]
        if t.data_location == onnx.TensorProto.EXTERNAL: return None
        return numpy_helper.to_array(t)
    if name in consts:
        return numpy_helper.to_array(consts[name].attribute[0].t)
    return None
cons = {}
for n in m.graph.node:
    for x in n.input: cons.setdefault(x, []).append(n)
remove, fused = set(), 0
for n in m.graph.node:
    if n.op_type != "Pad": continue
    users = cons.get(n.output[0], [])
    if len(users) != 1 or users[0].op_type != "Conv": continue
    mode = next((a.s.decode() for a in n.attribute if a.name == "mode"), "constant")
    assert mode == "constant", n.name
    conv = users[0]
    # Pad amounts are computed in-graph; Parakeet's depthwise convs use "same" padding of
    # (kernel - 1) / 2 on the time axis (AMD's script hard-codes 4 for kernel 9). The CPU
    # comparison below proves the result is identical.
    weight = inits[conv.input[1]]
    k = next((list(a.ints) for a in conv.attribute if a.name == "kernel_shape"), [weight.dims[-1]])[0]
    pads = [0, 0, (k - 1) // 2, 0, 0, (k - 1) // 2]
    existing = next((list(a.ints) for a in conv.attribute if a.name == "pads"), [0, 0])
    new = [existing[0] + pads[2], existing[1] + pads[5]]
    for a in list(conv.attribute):
        if a.name == "pads": conv.attribute.remove(a)
    conv.attribute.append(onnx.helper.make_attribute("pads", new))
    conv.input[0] = n.input[0]
    remove.add(id(n)); fused += 1
nodes = [n for n in m.graph.node if id(n) not in remove]
del m.graph.node[:]; m.graph.node.extend(nodes)
for i in m.graph.input:
    dims = i.type.tensor_type.shape.dim
    shape = [1, 128, 2992] if i.name == "audio_signal" else [1]
    for d, v in zip(dims, shape):
        d.ClearField("dim_param"); d.dim_value = v
print(f"fused {fused} Pad->Conv; Pad left: {sum(1 for n in m.graph.node if n.op_type == 'Pad')}")
out = os.path.join(src_dir, out_name)
onnx.save(m, out)  # tensors keep external_data -> encoder-model.onnx.data
print("saved", out, os.path.getsize(out))

# Verify: same output as the original on the CPU (real-scale random mel, and a padded short input).
rng = np.random.default_rng(0)
x = rng.standard_normal((1, 128, 2992)).astype(np.float32)
cases = [("full window", x, 2992), ("short, padded", np.where(np.arange(2992) < 900, x, 0).astype(np.float32), 900)]
so = ort.SessionOptions(); so.intra_op_num_threads = 8
a = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
b = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
for label, inp, n in cases:
    feed = {"audio_signal": inp, "length": np.array([n], dtype=np.int64)}
    ra, rb = a.run(None, feed), b.run(None, feed)
    diff = float(np.max(np.abs(ra[0] - rb[0]))); scale = float(np.max(np.abs(ra[0])))
    print(f"{label}: outputs {ra[0].shape} max|diff|={diff:.2e} (max|out|={scale:.2f}) lengths {ra[1]} vs {rb[1]}")
    assert diff <= 1e-4 * max(1.0, scale) and np.array_equal(ra[1], rb[1])
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
print(json.dumps({"file": out_name, "bytes": os.path.getsize(out), "sha256": h}))
