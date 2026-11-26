#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# KPEX is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#        http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
#

"""
KuPL backend for torch.compile(backend="kpex").

This module parses the FX GraphModule produced by torch.compile and rebuilds it as a
KuPL sgraph so the model can be executed in parallel using the KuPL runtime backend.
"""

import torch

try:
    from . import _C as _kpex

    _HAS__C = True
except Exception:
    _kpex = None
    _HAS__C = False


class KuplExecutorProxy:
    """Python wrapper over a C++ KuplExecutor instance.

    Prefers the standalone compiled ``custom_scheduler_forKupl`` module (as used by
    implement_example) when available, and falls back to ``kpex._C.kupl`` otherwise.
    """

    _standalone = None

    @classmethod
    def _load_standalone(cls):
        if cls._standalone is not None:
            return cls._standalone or None
        try:
            import custom_scheduler_forKupl as standalone

            cls._standalone = standalone
            return standalone
        except Exception:
            pass

        # Fall back: try to JIT-build the standalone module from implement_example if available.
        try:
            from torch.utils import cpp_extension
            import os

            impl_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "implement_example",
            )
            src = os.path.join(impl_dir, "custom_scheduler_forKupl.cpp")
            kupl_root = os.environ.get("KUPL_ROOT")
            if os.path.isfile(src) and kupl_root:
                build_dir = os.path.join(impl_dir, "build")
                os.makedirs(build_dir, exist_ok=True)
                extra_cflags = ["-fopenmp", "-I" + kupl_root + "/include"]
                extra_ldflags = ["-fopenmp", "-L" + kupl_root + "/lib", "-lkupl"]
                standalone = cpp_extension.load(
                    name="custom_scheduler_forKupl",
                    sources=[src],
                    extra_cflags=extra_cflags,
                    extra_ldflags=extra_ldflags,
                    build_directory=build_dir,
                    verbose=False,
                )
                cls._standalone = standalone
                return standalone
        except Exception as e:
            print("[kupl-backend] standalone build failed:", e)
        cls._standalone = False
        return None

    def __init__(self):
        standalone = self._load_standalone()
        if standalone:
            self.engine = standalone.KuplExecutor()
            self._backend = "standalone"
        elif _HAS__C and hasattr(_kpex, "kupl"):
            self.engine = _kpex.kupl.KuplExecutor()
            self._backend = "integrated"
        else:
            raise RuntimeError(
                "kpex._C.kupl is not available. "
                "Please build kpex with KUPL_ROOT configured."
            )
        self.placeholder_names = []

    def reset(self):
        self.engine.reset()

    def set_placeholder_names(self, names):
        self.placeholder_names = list(names)
        self.engine.set_placeholder_names(self.placeholder_names)

    def set_placeholder_shapes(self, shapes):
        self.engine.set_placeholder_shapes(shapes)

    def set_output_node_name(self, name):
        self.engine.set_output_node_name(name)

    def add_graph_node_with_deps(self, name, op, inputs, dims, overload=""):
        self.engine.add_graph_node_with_deps(name, op, inputs, dims, overload)

    def allocate_tensor(self, name, tensor):
        self.engine.allocate_tensor(name, tensor)

    def execute_with_kupl(self):
        out = self.engine.execute_with_kupl()
        if self._backend == "integrated" and hasattr(out, "shape") and out.dim() == 1:
            print(
                "[kupl-backend] WARNING: execute_with_kupl returned 1D tensor; "
                "prefer building the standalone custom_scheduler_forKupl module."
            )
        return out

    def ready(self):
        return self.engine.ready()


def _extract_op_info(target, target_str, args):
    """Extract op name and overload from an FX node target."""
    op_name = None
    overload = ""
    if "." in target_str and not target_str.startswith("<"):
        parts = target_str.split(".")
        if len(parts) >= 2:
            if parts[0] == "aten":
                op_name = parts[1]
            else:
                op_name = parts[0] + "." + parts[1]
        if len(parts) >= 3:
            overload = parts[2]

    if not op_name and hasattr(target, "__name__"):
        op_name = target.__name__

    if not op_name:
        op_name = target_str

    scalar_count = 0
    tensor_count = 0
    for arg in args:
        if isinstance(arg, torch.fx.Node):
            tensor_count += 1
        elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
            scalar_count += 1

    if op_name in ["add", "div", "sub", "mul"]:
        if scalar_count > 0 and tensor_count > 0:
            overload = "Scalar"
        elif tensor_count > 1:
            overload = "Tensor"
    elif not overload:
        if scalar_count > 0 and tensor_count > 0:
            overload = "Scalar"
        elif tensor_count > 1:
            overload = "Tensor"

    return op_name, overload


def _resolve_symint(value):
    """Resolve a SymInt to a concrete int when possible."""
    if isinstance(value, int):
        return value
    if hasattr(value, "node"):
        try:
            return value.node.maybe_as_int()
        except Exception:
            return 0
    return None


def _extract_extra_args(graph, node, op_name, args, kwargs):
    """Extract extra scalar/dimension args for special operators."""
    extra = {}

    def non_node_int_args():
        vals = []
        for a in args:
            if isinstance(a, torch.fx.Node):
                continue
            if isinstance(a, (list, tuple)):
                vals.extend(int(x) for x in a if not isinstance(x, torch.fx.Node))
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                vals.append(int(a))
        return vals

    if op_name == "full":
        shape = []
        for a in args:
            if isinstance(a, torch.fx.Node):
                continue
            if isinstance(a, (list, tuple)):
                shape = [int(x) for x in a]
        fill_value = None
        for a in args:
            if isinstance(a, torch.fx.Node):
                continue
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                fill_value = float(a)
        extra["full_shape"] = shape
        extra["full_fill"] = fill_value if fill_value is not None else 0.0
    elif op_name in ("permute", "reshape", "expand"):
        extra["dims"] = non_node_int_args()
    elif op_name == "slice":
        idx = [a for a in args if not isinstance(a, torch.fx.Node)]
        iv = [
            int(x)
            for x in idx
            if isinstance(x, (int, float)) and not isinstance(x, bool)
        ]
        extra["dim"] = iv[0] if len(iv) > 0 else 0
        extra["start"] = iv[1] if len(iv) > 1 else 0
        extra["end"] = iv[2] if len(iv) > 2 else -1
        extra["step"] = iv[3] if len(iv) > 3 else 1
    elif op_name == "slice_scatter":
        iv = [
            int(x)
            for x in args
            if not isinstance(x, torch.fx.Node)
            and isinstance(x, (int, float))
            and not isinstance(x, bool)
        ]
        extra["ss_dim"] = iv[0] if len(iv) > 0 else 0
        extra["ss_start"] = iv[1] if len(iv) > 1 else 0
        extra["ss_end"] = iv[2] if len(iv) > 2 else -1
        extra["ss_step"] = iv[3] if len(iv) > 3 else 1
    if op_name in ["add", "div", "sub", "mul", "addmm"]:
        idx = 0
        for a in args:
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                extra[f"scalar_{idx}"] = a
                idx += 1
    if op_name == "cat":
        idx = [a for a in args if not isinstance(a, torch.fx.Node)]
        iv = [
            int(x)
            for x in idx
            if isinstance(x, (int, float)) and not isinstance(x, bool)
        ]
        extra["cat_dim"] = iv[0] if len(iv) > 0 else 0
    if "iota" in op_name:
        iv = [
            int(x)
            for x in args
            if not isinstance(x, torch.fx.Node)
            and isinstance(x, (int, float))
            and not isinstance(x, bool)
        ]
        if iv:
            extra["iota_length"] = iv[0]
        if len(iv) >= 2:
            extra["iota_start"] = iv[1]
        if len(iv) >= 3:
            extra["iota_step"] = iv[2]
    return extra


class KuplBackendSession:
    """Builds a KuplExecutor from an FX GraphModule and runs it."""

    def __init__(self, gm, example_inputs):
        self.engine = KuplExecutorProxy()
        self._build(gm, example_inputs)
        self._output_index = self._find_output_index(gm)

    def _find_output_index(self, gm):
        for n in gm.graph.nodes:
            if n.op == "output":
                return n
        return None

    def _build(self, gm, example_inputs):
        graph = gm.graph

        placeholder_names = []
        placeholder_info = []
        for n in graph.nodes:
            if n.op != "placeholder":
                continue
            placeholder_names.append(n.name)
            val_meta = n.meta.get("val", None)
            if val_meta is not None and hasattr(val_meta, "shape"):
                shape_info = tuple(val_meta.shape)
                dtype_info = val_meta.dtype
            else:
                shape_info = None
                dtype_info = None
            placeholder_info.append(
                {"name": n.name, "shape": shape_info, "dtype": dtype_info}
            )

        # Build the basic scene for upstream graph: run meta-free parsing but pass a device tensor
        # If example_inputs are available use them for shape matching.
        example_tensors = list(example_inputs) if example_inputs is not None else []
        flat_example = []
        for t in example_tensors:
            if isinstance(t, (tuple, list)):
                flat_example.extend(t)
            else:
                flat_example.append(t)

        for n in graph.nodes:
            if n.op in ("call_function", "call_method"):
                target = n.target
                target_str = str(target)
                op_name, overload = _extract_op_info(target, target_str, n.args)
                extra = _extract_extra_args(graph, n, op_name, n.args, n.kwargs)
                input_names = [a.name for a in n.args if isinstance(a, torch.fx.Node)]

                node_overload = overload
                node_data = {
                    "name": n.name,
                    "op": op_name,
                    "overload": overload,
                    "inputs": input_names,
                    "extra_args": extra,
                }

                dims = self._build_dims(node_data)

                self.engine.add_graph_node_with_deps(
                    node_data["name"],
                    node_data["op"],
                    node_data["inputs"],
                    dims,
                    node_overload,
                )

        output_node_name = None
        for n in graph.nodes:
            if n.op == "output":
                first = n.args[0]
                if isinstance(first, tuple) and len(first) > 0:
                    first = first[0]
                if isinstance(first, torch.fx.Node):
                    output_node_name = first.name
                break

        valid_placeholder_infos = [
            info for info in placeholder_info if info["shape"] is not None
        ]
        valid_placeholder_names = [info["name"] for info in valid_placeholder_infos]
        shapes = [info["shape"] for info in valid_placeholder_infos]

        # If placeholders carry no shape metadata (common for graphs with no parameters),
        # fall back to using all placeholder names so their tensors can still be allocated
        # from example_inputs.
        if not valid_placeholder_names:
            print(
                "[build] fallback: no placeholder shape metadata, using all placeholders"
            )
            valid_placeholder_names = list(placeholder_names)
            shapes = [[] for _ in valid_placeholder_names]

        self.engine.set_placeholder_names(valid_placeholder_names)
        self.engine.set_placeholder_shapes(shapes)
        if output_node_name is not None:
            self.engine.set_output_node_name(output_node_name)

        # Allocate tensors from example_inputs by placeholder order.
        print(
            "[build] allocating",
            len(valid_placeholder_names),
            "placeholders from",
            len(flat_example),
            "example tensors",
        )
        for i, name in enumerate(valid_placeholder_names):
            if i < len(flat_example):
                self.engine.allocate_tensor(name, flat_example[i])

    def _build_dims(self, node_data):
        op = node_data["op"]
        extra = node_data.get("extra_args", {})

        if op == "slice":
            return [
                extra.get("dim", 0),
                extra.get("start", 0),
                extra.get("end", -1),
                extra.get("step", 1),
            ]
        if op in ["add", "div", "sub", "mul"]:
            scalar_0 = extra.get("scalar_0", 0)
            scalar_1 = extra.get("scalar_1", 0)
            has_explicit = scalar_0 != 0 or scalar_1 != 0
            if has_explicit:
                alpha = scalar_1 if scalar_1 != 0 else 1
                return [scalar_0, alpha]
            return []
        if op == "addmm":
            beta = extra.get("scalar_0", 1)
            alpha = extra.get("scalar_1", 1)
            return [beta, alpha]
        if op == "cat":
            return [extra.get("cat_dim", 0)]
        if op == "slice_scatter":
            return [
                extra.get("ss_dim", 0),
                extra.get("ss_start", 0),
                extra.get("ss_end", -1),
                extra.get("ss_step", 1),
            ]
        if op == "full":
            shape = list(extra.get("full_shape", []))
            return shape + [extra.get("full_fill", 0)]
        if "iota" in op:
            return [
                extra.get("iota_length", 0),
                extra.get("iota_start", 0),
                extra.get("iota_step", 1),
                0,
                0,
                0,
            ]
        if extra.get("dims"):
            return list(extra["dims"])
        return []

    def __call__(self, *args):
        # Flatten nested tuple/list args (e.g. a model whose forward takes a tuple of tensors).
        flat = []
        for a in args:
            if isinstance(a, (tuple, list)):
                flat.extend(a)
            else:
                flat.append(a)
        for i, name in enumerate(self.placeholders()):
            if i < len(flat):
                self.engine.allocate_tensor(name, flat[i])
        return self.engine.execute_with_kupl()

    def placeholders(self):
        return self.engine.placeholder_names


def kpex_compile_with_kupl(gm, example_inputs):
    session = KuplBackendSession(gm, example_inputs)
    return session.__call__


def kpex_backend(gm, example_inputs):
    return kpex_compile_with_kupl(gm, example_inputs)
