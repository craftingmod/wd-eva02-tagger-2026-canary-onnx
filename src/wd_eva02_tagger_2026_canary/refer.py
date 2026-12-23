import gc
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from safetensors.torch import load_file

torch.set_num_threads(12)
torch.set_num_interop_threads(1)
config = json.loads(Path("config.json").read_text(encoding="utf-8"))
output = Path("model_fp16.onnx")
if output.exists():
    raise FileExistsError(output)
temporary = output.with_name(f".{output.stem}-{uuid4().hex}.onnx")
try:
    print("Loading model weights", flush=True)
    model = timm.create_model(
        config["architecture"],
        num_classes=config["num_classes"],
        pretrained=False,
        **config["model_args"],
    ).eval()
    model.load_state_dict(load_file("model.safetensors"), strict=True)
    generator = torch.Generator().manual_seed(42)
    images = torch.rand((2, *config["pretrained_cfg"]["input_size"]), generator=generator) * 2 - 1
    with torch.inference_mode():
        print("Computing FP32 PyTorch reference", flush=True)
        reference = model(images).numpy()
        for module in model.modules():
            if hasattr(module, "fused_attn"):
                module.fused_attn = False
        model.half()
        print("Exporting FP16 ONNX", flush=True)
        torch.onnx.export(
            model,
            (images[:1].half(),),
            str(temporary),
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
    del model
    gc.collect()

    print("Checking ONNX graph and weight dtypes", flush=True)
    onnx.checker.check_model(str(temporary), full_check=True)
    graph = onnx.load(str(temporary)).graph
    assert graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    assert graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    weight_counts = {}
    for initializer in graph.initializer:
        name = onnx.TensorProto.DataType.Name(initializer.data_type)
        weight_counts[name] = weight_counts.get(name, 0) + 1
    print(f"Initializer dtypes: {weight_counts}", flush=True)
    assert weight_counts.get("FLOAT16", 0) > 0
    assert weight_counts.get("FLOAT", 0) == 0
    assert all(not initializer.external_data for initializer in graph.initializer)
    del graph
    gc.collect()

    print("Running ONNX Runtime CPU inference", flush=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 12
    session = ort.InferenceSession(str(temporary), options, providers=["CPUExecutionProvider"])
    input_array = images.half().numpy()
    for batch in (1, 2):
        logits, = session.run(["logits"], {"images": input_array[:batch]})
        assert logits.shape == (batch, config["num_classes"])
        assert logits.dtype == np.float16
        assert np.isfinite(logits).all()
        difference = np.abs(logits.astype(np.float32) - reference[:batch])
        print(f"Batch {batch}: max absolute difference={difference.max():.6f}; mean={difference.mean():.6f}", flush=True)
        assert difference.max() < 0.1 and difference.mean() < 0.02
    del session
    temporary.rename(output)
    print(f"Created {output.resolve()} ({output.stat().st_size} bytes)", flush=True)
finally:
    temporary.unlink(missing_ok=True)


## uv run --no-project --python 3.13 --index https://download.pytorch.org/whl/cpu --with 'torch==2.8.0+cpu' --with 'torchvision==0.23.0+cpu' --with 'timm>=1.0.19,<2' --with 'onnx>=1.18,<2' --with 'onnxruntime>=1.22,<2' python -u $conversionScript
