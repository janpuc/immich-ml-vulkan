"""End-to-end smoke test verifying Immich ML OrtSession executes ONNX inference on WebGpuExecutionProvider (Vulkan)."""

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from immich_ml.schemas import Shape
from immich_ml.sessions.ort import OrtSession, _providers_default
from immich_ml.sessions.policy import ShapePolicy


def make_test_model(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((16, 8)) * 0.25).astype(np.float32)
    b = (rng.standard_normal((8,)) * 0.1).astype(np.float32)

    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 16])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 8])
    w_init = helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.ravel().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, b.shape, b.ravel().tolist())

    matmul = helper.make_node("MatMul", ["x", "w"], ["mm"])
    add = helper.make_node("Add", ["mm", "b"], ["pre"])
    relu = helper.make_node("Relu", ["pre"], ["y"])
    graph = helper.make_graph([matmul, add, relu], "webgpu_smoke", [x_info], [y_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, path.as_posix())
    return w, b


def main() -> None:
    providers = _providers_default()
    print("Detected providers:", providers)
    assert providers[0] == "WebGpuExecutionProvider", f"Expected WebGpuExecutionProvider first, got {providers}"

    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.onnx"
        w, b = make_test_model(model_path)
        policy = ShapePolicy(dims=(Shape({"batch": 2}),))
        session = OrtSession(model_path, policy=policy)
        graph = session.for_shape(Shape({"batch": 2}))

        x = np.random.default_rng(11).standard_normal((2, 16)).astype(np.float32)
        ref = np.maximum(0.0, x @ w + b)
        (got,) = graph.infer(None, {"x": x})
        err = float(np.max(np.abs(got.astype(np.float32) - ref)))
        print(f"WebGpuExecutionProvider OrtSession max_abs_err={err:.3e} providers={graph._session.get_providers()}")
        assert "WebGpuExecutionProvider" in graph._session.get_providers()
        assert err < 1e-2, f"Output mismatch: max_abs_err={err}"
        print("SMOKE TEST PASS")


if __name__ == "__main__":
    main()
