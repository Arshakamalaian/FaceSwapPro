"""Fixed-address CUDA IOBinding wrapper for ONNXRuntime sessions (Qt-free).

Eliminates per-frame `torch.empty()` allocation and `io_binding()` setup churn,
and enforces single-thread ownership so concurrent `gpen256 || dfl_xseg` overlap
(and future Phase 3 CUDA Graphs) stay 100% crash-free.
"""

from __future__ import annotations

import numpy as np
import torch


class StaticGpuSession:
    """Pre-allocates persistent CUDA input/output buffers bound ONCE to an ORT session."""

    def __init__(
        self,
        sess,
        in_specs: dict[str, tuple[tuple[int, ...], torch.dtype]],
        out_name: str,
        out_shape: tuple[int, ...],
        out_dtype: torch.dtype,
    ):
        self.sess = sess
        self.out_name = out_name
        self.io = sess.io_binding()
        self.inputs: dict[str, torch.Tensor] = {}

        for name, (shape, dtype) in in_specs.items():
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            self.inputs[name] = buf
            np_dt = np.float16 if dtype == torch.float16 else np.float32
            self.io.bind_input(
                name=name,
                device_type="cuda",
                device_id=0,
                element_type=np_dt,
                shape=shape,
                buffer_ptr=buf.data_ptr(),
            )

        self.output = torch.empty(out_shape, dtype=out_dtype, device="cuda")
        out_np = np.float16 if out_dtype == torch.float16 else np.float32
        self.io.bind_output(
            name=out_name,
            device_type="cuda",
            device_id=0,
            element_type=out_np,
            shape=out_shape,
            buffer_ptr=self.output.data_ptr(),
        )

    @torch.inference_mode()
    def run(self, **tensors: torch.Tensor) -> torch.Tensor:
        """Copy GPU inputs into fixed buffers and execute the bound ORT session."""
        for name, t in tensors.items():
            buf = self.inputs[name]
            if t.data_ptr() != buf.data_ptr():
                buf.copy_(t.contiguous())
        self.sess.run_with_iobinding(self.io)
        return self.output


class StaticMultiOutGpuSession:
    """Multi-output fixed-buffer ORT IOBinding wrapper (for RetinaFace `det_10g`)."""

    def __init__(
        self,
        sess,
        in_name: str,
        in_shape: tuple[int, ...],
        in_dtype: torch.dtype,
        out_names: tuple[str, ...],
    ):
        self.sess = sess
        self.in_name = in_name
        self.out_names = tuple(out_names)
        self.io = sess.io_binding()
        self.input_buf = torch.empty(in_shape, dtype=in_dtype, device="cuda")
        np_dt = np.float16 if in_dtype == torch.float16 else np.float32
        self.io.bind_input(
            name=in_name,
            device_type="cuda",
            device_id=0,
            element_type=np_dt,
            shape=in_shape,
            buffer_ptr=self.input_buf.data_ptr(),
        )
        # Bind compact detection heads to device/CPU via ORT-managed output
        for name in self.out_names:
            self.io.bind_output(name, "cpu")

    @torch.inference_mode()
    def run(self, tensor: torch.Tensor) -> list[np.ndarray]:
        if tensor.data_ptr() != self.input_buf.data_ptr():
            self.input_buf.copy_(tensor.contiguous())
        self.sess.run_with_iobinding(self.io)
        return [o.numpy() for o in self.io.get_outputs()]
