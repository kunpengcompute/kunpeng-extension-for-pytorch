/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 *
 * KPEX is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *        http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include "bind.h"

#include <torch/extension.h>
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <chrono>
#include <atomic>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/InferenceMode.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// KuPL library include
#include "kupl.h"

namespace kupl {
namespace py = pybind11;

// ============================================================================
// Data Structures
// ============================================================================

struct ExecutionNode {
    std::string name;
    std::string op_name;                  // Original FX op name (e.g., "mm", "add")
    std::string aten_op_name;             // Fully qualified aten name (e.g., "aten::mm")
    std::string overload_name;            // Overload name (e.g., "Tensor", "Scalar", "")
    std::vector<std::string> input_names; // Dependencies (nodes this depends on)
    std::vector<double> dims;             // Extra args: permute dims, slice params, scalar values (int or float)
};

struct NodeArgs {
    int node_id;
    std::vector<at::Tensor> *tensor_arena;
    std::unordered_map<std::string, at::Tensor> *tensor_map;
    ExecutionNode *node;
    kupl_egroup_h egroup; // Executor group for parallelism

    NodeArgs(int id, std::vector<at::Tensor> *arena, std::unordered_map<std::string, at::Tensor> *map, ExecutionNode *n,
             kupl_egroup_h egroup)
        : node_id(id), tensor_arena(arena), tensor_map(map), node(n), egroup(egroup)
    {
    }
};

// ============================================================================
// KuPL Executor Class
// ============================================================================

class KuplExecutor {
private:
    std::unordered_map<std::string, at::Tensor> tensor_arena;
    std::vector<ExecutionNode> graph_nodes;
    std::vector<std::vector<int64_t>> placeholder_shapes;
    std::vector<std::string> _placeholder_names; // Names of placeholder nodes to skip
    std::string _output_node_name;               // Name of the FX output node (the actual model output)

    // KuPL handles
    kupl_graph_h graph = nullptr;
    kupl_sgraph_h sgraph = nullptr;
    std::vector<kupl_sgraph_node_h> sgraph_nodes;
    kupl_egroup_h node_egroup;

    std::chrono::high_resolution_clock::time_point execution_start_time;

    // Resolve FX operator name to PyTorch aten operator name
    // Uses GENERIC fallback parsing - tries multiple variants
    std::pair<std::string, std::string> resolve_operator_name(const std::string &fx_op_name)
    {
        // Try direct lookup first (for "aten.mm.default" format)
        std::string name = fx_op_name;
        std::string overload = "";

        // If it contains "::", it's already in aten format
        if (name.find("::") != std::string::npos) {
            size_t last_colons = name.find_last_of("::");
            size_t second_last = name.find_last_of(":", last_colons > 0 ? last_colons - 1 : 0);
            if (second_last != std::string::npos && last_colons - second_last > 2) {
                overload = name.substr(last_colons + 1);
                name = name.substr(0, last_colons);
            }
            if (overload == "default") {
                overload = "";
            }
            return {name, overload};
        }

        // Try to parse "aten.mm.default" or "aten.add.Tensor" format
        if (name.find('.') != std::string::npos) {
            size_t first_dot = name.find('.');
            std::string prefix = name.substr(0, first_dot);
            std::string rest = name.substr(first_dot + 1);

            // If prefix is "aten", convert "mm.default" -> "aten::mm" or "add.Tensor" -> "aten::add.Tensor"
            if (prefix == "aten") {
                // Convert rest by replacing '.' with "::" for the namespace separator
                // "mm.default" -> "aten::mm" (with default overload ignored)
                // "add.Tensor" -> "aten::add.Tensor" (Tensor is part of the name)
                size_t dot_pos = rest.find('.');
                if (dot_pos != std::string::npos) {
                    std::string op_name = rest.substr(0, dot_pos);
                    std::string maybe_overload = rest.substr(dot_pos + 1);

                    // If the second part looks like an overload (default, Tensor, etc), embed it in name
                    if (maybe_overload == "default") {
                        name = "aten::" + op_name;
                        overload = "";
                    } else {
                        // Embed the overload in the operator name: "aten::add.Tensor"
                        name = "aten::" + op_name + "." + maybe_overload;
                        overload = "";
                    }
                } else {
                    name = "aten::" + rest;
                    overload = "";
                }
                return {name, overload};
            }

            // Handle prims namespace operators - keep them as prims:: prefix
            // e.g., "prims.convert_element_type.default" -> "prims::convert_element_type"
            if (prefix == "prims") {
                size_t dot_pos = rest.find('.');
                if (dot_pos != std::string::npos) {
                    std::string op_name = rest.substr(0, dot_pos);
                    std::string maybe_overload = rest.substr(dot_pos + 1);
                    if (maybe_overload == "default") {
                        name = "prims::" + op_name;
                        overload = "";
                    } else {
                        name = "prims::" + op_name + "." + maybe_overload;
                        overload = "";
                    }
                } else {
                    name = "prims::" + rest;
                    overload = "";
                }
                return {name, overload};
            }

            // Otherwise just prefix with aten::
            name = "aten::" + prefix;
            return {name, overload};
        }

        // Simple name like "mm" - try as-is with aten:: prefix
        return {"aten::" + name, ""};
    }

    // Schema-aware dispatch - auto-detects operator signature
    torch::Tensor dispatch_generic(const c10::OperatorHandle &op_handle, const ExecutionNode &node,
                                   std::vector<torch::Tensor> &inputs)
    {
        std::clog << "  [KuPL] Schema-aware dispatch for op: " << node.op_name << " -> " << node.aten_op_name
                  << std::endl;

        // Debug: Print dims passed from Python
        std::clog << "    DEBUG dims from Python: [";
        for (size_t i = 0; i < node.dims.size(); i++) {
            if (i > 0)
                std::clog << ", ";
            std::clog << node.dims[i];
        }
        std::clog << "]" << std::endl;

        // Get schema to understand argument types
        const auto &schema = op_handle.schema();
        std::clog << "    DEBUG Schema: " << schema.name() << "(";
        bool first = true;
        for (const auto &arg : schema.arguments()) {
            if (!first)
                std::clog << ", ";
            std::clog << arg.type()->str();
            first = false;
        }
        std::clog << ") -> " << schema.returns()[0].type()->str() << std::endl;

        // Build stack by iterating schema arguments
        // Tensor args come from inputs vector, scalar args come from node.dims
        c10::Stack stack;
        size_t tensor_idx = 0;
        size_t dim_idx = 0;

        for (const auto &arg : schema.arguments()) {
            const auto &arg_type = arg.type();

            // Check if this argument is a Tensor type
            bool is_tensor = arg_type->kind() == c10::TypeKind::TensorType;

            if (is_tensor) {
                if (tensor_idx < inputs.size()) {
                    stack.push_back(inputs[tensor_idx++]);
                } else {
                    throw std::runtime_error("Not enough tensor inputs for operator " + node.op_name);
                }
            } else if (arg_type->kind() == c10::TypeKind::IntType) {
                // Single int argument
                if (dim_idx < node.dims.size()) {
                    stack.push_back(static_cast<int64_t>(node.dims[dim_idx++]));
                } else {
                    stack.push_back(int64_t(0)); // Default
                }
            } else if (arg_type->kind() == c10::TypeKind::SymIntType) {
                // SymInt argument (used in slice, etc.)
                if (dim_idx < node.dims.size()) {
                    stack.push_back(c10::SymInt(static_cast<int64_t>(node.dims[dim_idx++])));
                } else {
                    stack.push_back(c10::SymInt(0)); // Default
                }
            } else if (arg_type->kind() == c10::TypeKind::OptionalType) {
                // Optional type - check inner type
                auto inner_type = arg_type->cast<c10::OptionalType>()->getElementType();
                if (inner_type->kind() == c10::TypeKind::IntType) {
                    // std::optional<int64_t> - used by slice for start/end
                    if (dim_idx < node.dims.size()) {
                        int64_t val = static_cast<int64_t>(node.dims[dim_idx++]);
                        if (val == INT64_MIN) {
                            stack.push_back(c10::IValue(std::nullopt));
                        } else {
                            stack.push_back(c10::IValue(val));
                        }
                    } else {
                        stack.push_back(c10::IValue(std::nullopt));
                    }
                } else if (inner_type->kind() == c10::TypeKind::SymIntType) {
                    // std::optional<c10::SymInt>
                    if (dim_idx < node.dims.size()) {
                        int64_t val = static_cast<int64_t>(node.dims[dim_idx++]);
                        if (val == INT64_MIN) {
                            stack.push_back(c10::IValue(std::nullopt));
                        } else {
                            stack.push_back(c10::IValue(c10::SymInt(val)));
                        }
                    } else {
                        stack.push_back(c10::IValue(std::nullopt));
                    }
                } else {
                    // Other optional types - default to nullopt
                    stack.push_back(c10::IValue(std::nullopt));
                }
            } else if (arg_type->kind() == c10::TypeKind::ListType) {
                // List type (e.g., int[]) - collect dims for this list
                const auto &elem_type = arg_type->cast<c10::ListType>()->getElementType();
                if (elem_type->kind() == c10::TypeKind::IntType) {
                    // For int[] args, collect dims for this list
                    // Special case: for full with 0-D tensor, dims might contain only the fill value (a float)
                    // In this case, we should return an empty list for size
                    std::vector<int64_t> dims_vec;
                    while (dim_idx < node.dims.size()) {
                        double dval = node.dims[dim_idx];
                        // Check if this looks like a fill value (float that can't be int) vs actual dimension
                        if (dval != static_cast<int64_t>(dval)) {
                            // This is a float (like -inf) that can't be cleanly converted to int
                            // It's likely the fill value, not a dimension - stop here
                            break;
                        }
                        dims_vec.push_back(static_cast<int64_t>(dval));
                        dim_idx++;
                    }
                    stack.push_back(c10::IValue(dims_vec));
                } else if (elem_type->kind() == c10::TypeKind::TensorType) {
                    // For Tensor[] args, collect remaining tensors as a list
                    c10::List<c10::IValue> tensor_list_ival(c10::TensorType::get());
                    while (tensor_idx < inputs.size()) {
                        tensor_list_ival.push_back(c10::IValue(inputs[tensor_idx++]));
                    }
                    stack.push_back(c10::IValue(tensor_list_ival));
                } else {
                    // Other list types - create empty list with proper type
                    c10::List<c10::IValue> empty_list(c10::IntType::get());
                    stack.push_back(c10::IValue(empty_list));
                }
            } else if (arg_type->kind() == c10::TypeKind::BoolType) {
                // Bool type - use 0/1 from dims as boolean
                if (dim_idx < node.dims.size()) {
                    int bool_val = static_cast<int>(node.dims[dim_idx++]);
                    stack.push_back(c10::IValue(bool_val != 0));
                } else {
                    stack.push_back(c10::IValue(false));
                }
            } else if (arg_type->kind() == c10::TypeKind::DeviceObjType) {
                // Device type - construct from device index (0 = CPU)
                if (dim_idx < node.dims.size()) {
                    int device_idx = static_cast<int>(node.dims[dim_idx++]);
                    stack.push_back(c10::IValue(c10::Device(c10::DeviceType::CPU, device_idx)));
                } else {
                    stack.push_back(c10::IValue(c10::Device(c10::DeviceType::CPU, 0)));
                }
            } else {
                // Scalar or other types
                // Check if this is a Scalar type by looking at the type string
                // Scalar arguments appear as "Scalar" in the schema
                std::string type_str = arg_type->str();
                bool is_scalar_arg = (type_str.find("Scalar") != std::string::npos);

                if (dim_idx < node.dims.size()) {
                    double val = node.dims[dim_idx++];
                    if (is_scalar_arg) {
                        // Wrap Scalar arguments as c10::Scalar (supports int and float)
                        stack.push_back(c10::IValue(c10::Scalar(val)));
                    } else {
                        stack.push_back(c10::IValue(static_cast<int64_t>(val)));
                    }
                } else {
                    if (is_scalar_arg) {
                        stack.push_back(c10::IValue(c10::Scalar(0)));
                    } else {
                        stack.push_back(c10::IValue(0));
                    }
                }
            }
        }

        std::clog << "  Stack size before callBoxed: " << stack.size() << std::endl;
        // Debug: print stack contents before call
        for (size_t si = 0; si < stack.size(); si++) {
            std::clog << "    Stack[" << si << "]: " << stack[si].tagKind();
            // Print detailed value info
            if (stack[si].isTensor()) {
                std::clog << " shape=" << stack[si].toTensor().sizes();
            } else if (stack[si].isInt()) {
                std::clog << " value=" << stack[si].toInt();
            } else if (stack[si].isDevice()) {
                std::clog << " device=" << stack[si].toDevice();
            } else if (stack[si].isScalar()) {
                std::clog << " scalar=" << stack[si].toScalar();
            } else if (stack[si].isList()) {
                const auto &list = stack[si].toList();
                std::clog << " list_size=" << list.size();
                // Print contents of the list
                for (size_t li = 0; li < list.size(); li++) {
                    std::clog << "      [" << li << "]: " << list[li].tagKind();
                    if (list[li].isInt()) {
                        std::clog << "=" << list[li].toInt();
                    }
                    std::clog << std::endl;
                }
            }
            std::clog << std::endl;
        }
        // Call via boxed dispatch - schema handles type matching
        // Note: PyTorch/pybind may throw pybind11::error_already_set which inherits from std::exception
        try {
            op_handle.callBoxed(&stack);
        } catch (const std::exception &e) {
            std::string what_str(e.what());
            std::cerr << "  EXCEPTION in callBoxed for " << node.aten_op_name << ": " << what_str << std::endl;
            std::cerr << "  Exception type: " << typeid(e).name() << std::endl;

            // Check if this is PyTorch internal meta-function bug (e.g., _iota_meta)
            // In this case, try to fall back to direct at:: calls to bypass the meta-function routing
            bool is_meta_bug = (what_str.find("_iota_meta") != std::string::npos ||
                                what_str.find("empty() received an invalid combination") != std::string::npos);

            if (is_meta_bug) {
                std::cerr << "  PyTorch internal meta-function bug detected, attempting direct at:: fallback..."
                          << std::endl;

                at::Tensor result;
                bool fallback_success = false;

                // For permute operations, call at::permute directly
                if (node.aten_op_name == "aten::permute" && stack.size() >= 2) {
                    try {
                        at::Tensor input = stack[0].toTensor();
                        c10::List<c10::IValue> dims_list = stack[1].toList();
                        std::vector<long> dims;
                        dims.reserve(dims_list.size());
                        for (size_t i = 0; i < dims_list.size(); i++) {
                            dims.push_back(dims_list.get(i).toInt());
                        }
                        result = at::permute(input, dims);
                        fallback_success = true;
                        std::clog << "  Direct at::permute fallback succeeded" << std::endl;
                    } catch (const std::exception &fallback_e) {
                        std::cerr << "  Direct at::permute fallback also failed: " << fallback_e.what() << std::endl;
                    }
                }

                if (fallback_success) {
                    stack.clear();
                    stack.push_back(result);
                    return result;
                }
            }

            // If fallback didn't work or wasn't applicable, re-throw the original exception
            throw;
        }
        std::clog << "  Stack size after callBoxed: " << stack.size() << std::endl;

        if (stack.empty()) {
            throw std::runtime_error("Operator " + node.op_name + " returned empty stack");
        }

        c10::IValue ival = stack.back();
        stack.pop_back();

        if (ival.isNone()) {
            throw std::runtime_error("Operator " + node.op_name + " returned None");
        }

        at::Tensor result = ival.toTensor();
        return result;
    }

    // Execute a single node using GENERIC dispatch
    torch::Tensor execute_single_node(const ExecutionNode &node)
    {
        std::clog << "  [KuPL] Executing node: " << node.name << " op=" << node.op_name
                  << " inputs=" << node.input_names.size() << std::endl;

        // Resolve operator name - use node.overload_name if passed from Python,
        // otherwise fall back to resolve_operator_name
        std::string base_name;
        std::string overload_name;

        // If Python passed an explicit overload, use it directly
        // The op_name from Python should be the full aten name like "aten::slice.Tensor"
        if (node.op_name.find("aten::") == 0) {
            // Python passed a full aten name - extract properly
            size_t last_colons = node.op_name.find_last_of(':');
            size_t second_last = node.op_name.find_last_of(':', last_colons > 0 ? last_colons - 1 : 0);
            if (second_last != std::string::npos && last_colons - second_last > 2) {
                // Has overload embedded: "aten::slice.Tensor"
                base_name = node.op_name.substr(0, last_colons);
                overload_name = node.op_name.substr(last_colons + 1);
                if (overload_name == "default") {
                    overload_name = "";
                }
            } else {
                // No overload embedded: "aten::slice"
                base_name = node.op_name;
                overload_name = "";
            }

            // If Python also passed a separate overload name, use it
            if (!node.overload_name.empty() && overload_name.empty()) {
                overload_name = node.overload_name;
            }
        } else {
            // Simple op name like "mm" or "slice" - use resolve_operator_name
            auto resolved = resolve_operator_name(node.op_name);
            base_name = resolved.first;
            overload_name = resolved.second;

            // If Python passed an explicit overload, use it
            if (!node.overload_name.empty()) {
                overload_name = node.overload_name;
            }
        }

        // Store the resolved aten name for debugging
        const_cast<ExecutionNode &>(node).aten_op_name = base_name;
        const_cast<ExecutionNode &>(node).overload_name = overload_name;

        c10::OperatorName op_name(base_name, overload_name);
        // std::clog << "    DEBUG Looking for op: name='" << op_name.name << "' overload='" << op_name.overload_name << "'" << std::endl;
        auto op_handle = c10::Dispatcher::singleton().findOp(op_name);

        if (!op_handle.has_value()) {
            // Try without overload (empty string) - handles cases where default overload exists
            c10::OperatorName try_name(base_name, "");
            op_handle = c10::Dispatcher::singleton().findOp(try_name);

            if (!op_handle.has_value()) {
                // Last resort: try with "default" overload
                try_name = c10::OperatorName(base_name, "default");
                op_handle = c10::Dispatcher::singleton().findOp(try_name);
            }
        }

        if (!op_handle.has_value()) {
            throw std::runtime_error("Operator not found: " + base_name);
        }

        // Get input tensors from arena
        std::vector<at::Tensor> inputs;
        for (const auto &input_name : node.input_names) {
            if (tensor_arena.find(input_name) == tensor_arena.end()) {
                throw std::runtime_error("Tensor not found in arena: " + input_name);
            }
            at::Tensor tensor = tensor_arena[input_name];
            // std::clog << "    DEBUG " << node.name << " input '" << input_name
            //           << "' shape=" << tensor.sizes() << " is_contiguous=" << tensor.is_contiguous() << std::endl;
            inputs.push_back(tensor);
        }

        // Use GENERIC boxed dispatch (dereference the optional)
        auto now = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
        std::clog << "[" << ms << "us] start dispatch_generic: " << node.name << std::endl;
        std::clog.flush();
        at::Tensor result = dispatch_generic(*op_handle, node, inputs);
        auto now2 = std::chrono::high_resolution_clock::now();
        auto ms2 = std::chrono::duration_cast<std::chrono::microseconds>(now2.time_since_epoch()).count();
        std::clog << "[" << ms2 << "us (+" << (ms2 - ms) << "us)] end dispatch_generic: " << node.name << std::endl;
        std::clog.flush();

        tensor_arena[node.name] = result;
        return result;
    }

    // Node execution function for KuPL sgraph
    static void sgraph_node_func(void *args)
    {
        NodeArgs *node_args = static_cast<NodeArgs *>(args);
        int node_id = node_args->node_id;
        // Execute node using the global executor instance
        KuplExecutor *executor = get_executor();
        if (executor && node_id < (int)executor->graph_nodes.size() && node_id >= 0) {
            auto now = std::chrono::high_resolution_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
            std::clog << "[" << ms << "us] Executing node: " << executor->graph_nodes[node_id].name << std::endl;
            std::clog.flush();
            executor->execute_single_node(executor->graph_nodes[node_id]);
            auto now2 = std::chrono::high_resolution_clock::now();
            auto ms2 = std::chrono::duration_cast<std::chrono::microseconds>(now2.time_since_epoch()).count();
            std::clog << "[" << ms2 << "us (+" << (ms2 - ms)
                      << "us)] Completed node: " << executor->graph_nodes[node_id].name << std::endl;
            std::clog.flush();
        } else {
            std::clog << "[KuPL] ERROR: executor is null or node_id " << node_id << " out of bounds!" << std::endl;
            std::clog.flush();
        }
    }

    kupl_sgraph_node_h add_node(kupl_sgraph_h sgraph, kupl_sgraph_node_func_t node_func, kupl_egroup_h egroup,
                                NodeArgs *node_args)
    {
        kupl_sgraph_node_desc_t desc = {
            .field_mask = KUPL_SGRAPH_NODE_DESC_FIELD_EGROUP,
            .func = node_func,
            .args = node_args,
            .egroup = egroup,
        };
        return kupl_sgraph_add_node(sgraph, &desc);
    }

    kupl_egroup_h egroup_create(int start_eid, int executors_num)
    {
        int exe[executors_num];
        for (int i = 0; i < executors_num; i++) {
            exe[i] = start_eid + i;
        }
        return kupl_egroup_create(exe, executors_num);
    }

    // Build KuPL sgraph from collected nodes with dependencies
    void build_sgraph()
    {
        std::clog << "\n[KuPL] Building sgraph with " << graph_nodes.size() << " nodes" << std::endl;
        std::clog.flush();

        // Graph coloring for parallel branch execution:
        // - Each independent computation branch gets a unique "color" (thread pool)
        // - Nodes in the same branch use the same thread pool
        // - Join nodes (merging branches) use thread 0 (shared pool)

        // First pass: Assign colors to all nodes based on their dependencies
        std::unordered_map<std::string, int> node_colors;
        int next_color = 1;

        for (const auto &node : graph_nodes) {
            // Count non-placeholder dependencies
            std::vector<std::string> non_placeholder_deps;
            for (const auto &input_name : node.input_names) {
                bool is_placeholder = false;
                for (const auto &placeholder : _placeholder_names) {
                    if (input_name == placeholder) {
                        is_placeholder = true;
                        break;
                    }
                }
                if (!is_placeholder) {
                    non_placeholder_deps.push_back(input_name);
                }
            }

            if (non_placeholder_deps.empty()) {
                // Source node: assign a new unique color (branch)
                node_colors[node.name] = next_color;
                next_color++;
            } else {
                // Check colors of all non-placeholder dependencies
                int first_color = -1;
                bool all_same_color = true;
                for (const auto &dep : non_placeholder_deps) {
                    auto it = node_colors.find(dep);
                    if (it != node_colors.end()) {
                        if (first_color == -1) {
                            first_color = it->second;
                        } else if (it->second != first_color) {
                            all_same_color = false;
                            break;
                        }
                    }
                }

                if (all_same_color && first_color != -1) {
                    // All inputs from same color branch - use that color
                    node_colors[node.name] = first_color;
                } else {
                    // Join point or first-seen dependency - use shared pool (color 0)
                    node_colors[node.name] = 0;
                }
            }
        }
        int max_threads = kupl_get_num_executors(); // Get from KuPL runtime
        std::clog << "[KuPL] Detected " << max_threads << " executors from kupl_get_num_executors()" << std::endl;

        int node_id = 0;
        for (const auto &node : graph_nodes) {
            int color = node_colors[node.name];

            // Print the coloring to understand the branch structure
            std::clog << "[KuPL] Node coloring for branch assignment:" << std::endl;
            std::clog << "  [KuPL] Node " << node_id << " " << node.name << " color=" << color << std::endl;
            std::clog.flush();

            if (color == 0) {
                // Join node or shared pool node - use round-robin distribution across all threads
                static std::atomic<int> zero_color_rr(0);
                int thread_id = zero_color_rr++ % max_threads;
                node_egroup = egroup_create(thread_id, 1);
            } else {
                // Branch node - use dedicated thread for that branch
                // Map color to a thread: color 1 -> thread 0, color 2 -> thread 1, color 3 -> thread 2, etc.
                // Use (color - 1) % max_threads to distribute colors across available threads
                int thread_id = (color - 1) % max_threads;
                node_egroup = egroup_create(thread_id, 1);
            }

            // Create node arguments - store node_id to find node in graph_nodes
            NodeArgs *args =
                new NodeArgs(node_id, nullptr, &tensor_arena, const_cast<ExecutionNode *>(&node), node_egroup);

            std::clog << "  [KuPL] Adding node " << node.name << " to sgraph..." << std::endl;
            std::clog.flush();
            // Create sgraph node descriptor - approach like kupl/example/dynamic_parallelism_scaling/dynamic_parallelism_scaling.cpp
            auto sgraph_node = add_node(sgraph, sgraph_node_func, node_egroup, args);
            sgraph_nodes.push_back(sgraph_node);

            node_id++;
        }

        std::clog << "[KuPL] All nodes added, now adding dependencies..." << std::endl;
        std::clog.flush();

        // Add dependencies (edges) between nodes
        // For each node, add edges from its input dependencies
        int dep_count = 0;
        for (size_t i = 0; i < graph_nodes.size(); ++i) {
            const auto &node = graph_nodes[i];
            for (const auto &input_name : node.input_names) {
                // Skip placeholder inputs - they're pre-allocated in tensor_arena
                // They don't need to be computed by sgraph nodes
                bool is_placeholder = false;
                for (const auto &placeholder : _placeholder_names) {
                    if (input_name == placeholder) {
                        is_placeholder = true;
                        break;
                    }
                }
                if (is_placeholder) {
                    continue;
                }

                // Find the node that produces this input
                for (size_t j = 0; j < graph_nodes.size(); ++j) {
                    if (graph_nodes[j].name == input_name) {
                        // j produces input_name, i depends on it
                        // So j -> i (j must complete before i)
                        std::clog << "  [KuPL] Adding dep: " << graph_nodes[j].name << " -> " << node.name << std::endl;
                        std::clog.flush();
                        kupl_sgraph_add_dep(sgraph_nodes[j], sgraph_nodes[i]);
                        dep_count++;
                        break;
                    }
                }
            }
        }

        std::clog << "[KuPL] sgraph build complete with " << dep_count << " dependencies" << std::endl;
        std::clog << "[KuPL] sgraph_nodes count: " << sgraph_nodes.size() << std::endl;
        std::clog.flush();
    }

    // Static executor instance for sgraph node callbacks
    static KuplExecutor *g_executor;

    static KuplExecutor *get_executor()
    {
        return g_executor;
    }
    static void set_executor(KuplExecutor *e)
    {
        g_executor = e;
    }

public:
    KuplExecutor()
    {
        graph = kupl_graph_create(KUPL_ALL_EXECUTORS);
        sgraph = kupl_sgraph_create();

        set_executor(this);
    }

    ~KuplExecutor()
    {
        // Clear the static executor pointer before destruction
        if (g_executor == this) {
            g_executor = nullptr;
        }

        // Clear tensor_arena first to release any references to tensors
        // This must happen before destroying the KuPL objects
        tensor_arena.clear();

        if (node_egroup)
            kupl_egroup_destroy(node_egroup);
        if (sgraph)
            kupl_sgraph_destroy(sgraph);
        if (graph)
            kupl_graph_destroy(graph);
    }

    void allocate_tensor(const std::string &name, const torch::Tensor &tensor)
    {
        tensor_arena[name] = tensor;
    }

    void set_placeholder_shapes(const std::vector<std::vector<int64_t>> &shapes)
    {
        placeholder_shapes = shapes;
    }

    void set_placeholder_names(const std::vector<std::string> &names)
    {
        _placeholder_names = names;
    }

    void set_output_node_name(const std::string &name)
    {
        _output_node_name = name;
    }

    // Add graph node WITH dependencies from FX graph
    void add_graph_node_with_deps(const std::string &name, const std::string &op,
                                  const std::vector<std::string> &input_deps, const std::vector<double> &dims,
                                  const std::string &overload = "")
    {
        graph_nodes.push_back({name, op, "", overload, input_deps, dims});
    }

    // Execute using KuPL sgraph
    torch::Tensor execute_with_kupl()
    {
        std::clog << "\n[KuPL] Executing sgraph with " << graph_nodes.size() << " nodes" << std::endl;
        std::clog.flush();

        execution_start_time = std::chrono::high_resolution_clock::now();

        // Build sgraph if not already built
        if (sgraph_nodes.empty()) {
            std::clog << "[KuPL] Building sgraph..." << std::endl;
            std::clog.flush();
            build_sgraph();
            std::clog << "[KuPL] sgraph built successfully" << std::endl;
            std::clog.flush();
        } else {
            std::clog << "[KuPL] sgraph already built, reusing" << std::endl;
            std::clog.flush();
        }

        // Submit sgraph task to dynamic graph
        std::clog << "[KuPL] Submitting sgraph task..." << std::endl;
        std::clog.flush();
        kupl_sgraph_task_desc_t desc = {.field_mask = 0, .sgraph = sgraph};

        kupl_task_info_t info = {
            .type = KUPL_TASK_TYPE_SGRAPH,
            .desc = &desc,
        };

        std::clog << "[KuPL] Calling kupl_graph_submit..." << std::endl;
        std::clog.flush();
        int submit_result = kupl_graph_submit(graph, &info);
        std::clog << "[KuPL] kupl_graph_submit returned: " << submit_result << std::endl;
        std::clog.flush();

        std::clog << "[KuPL] Calling kupl_graph_wait..." << std::endl;
        std::clog.flush();
        kupl_graph_wait(graph);
        std::clog << "[KuPL] kupl_graph_wait returned" << std::endl;
        std::clog.flush();

        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration<double>(now - execution_start_time).count();
        std::clog << "[KuPL] sgraph execution completed in " << elapsed << " seconds" << std::endl;

        // Get result tensor - use _output_node_name if set, otherwise fallback to last node
        std::string result_node_name;
        if (!_output_node_name.empty()) {
            result_node_name = _output_node_name;
        } else if (!graph_nodes.empty()) {
            result_node_name = graph_nodes.back().name;
        } else {
            throw std::runtime_error("No graph nodes to get result from");
        }

        // Debug: Check what's in tensor_arena for the result node
        std::clog << "\n[KuPL] execute_with_kupl: result_node_name=" << result_node_name << std::endl;
        if (tensor_arena.find(result_node_name) != tensor_arena.end()) {
            const auto &result_tensor = tensor_arena[result_node_name];
            std::clog << "  Result shape: " << result_tensor.sizes() << std::endl;
            if (result_tensor.numel() > 0) {
                // Use item() which handles any dtype properly
                torch::Scalar first_scalar = result_tensor.flatten()[0].item();
                std::clog << "  Result first element: " << first_scalar << std::endl;
            }
        } else {
            std::cerr << "  ERROR: Node " << result_node_name << " not found in tensor_arena!" << std::endl;
        }

        return tensor_arena[result_node_name];
    }

    bool ready() const
    {
        return !graph_nodes.empty();
    }

    void reset()
    {
        graph_nodes.clear();
        sgraph_nodes.clear();
    }
};

// Initialize static member
KuplExecutor *KuplExecutor::g_executor = nullptr;

void bind(pybind11::module &m)
{
    auto submodule = m.def_submodule("kupl");
    py::class_<KuplExecutor>(submodule, "KuplExecutor")
        .def(py::init<>())
        .def("allocate_tensor", &KuplExecutor::allocate_tensor)
        .def("set_placeholder_shapes", &KuplExecutor::set_placeholder_shapes)
        .def("set_placeholder_names", &KuplExecutor::set_placeholder_names)
        .def("set_output_node_name", &KuplExecutor::set_output_node_name)
        .def("add_graph_node_with_deps", &KuplExecutor::add_graph_node_with_deps)
        .def("execute_with_kupl", &KuplExecutor::execute_with_kupl)
        .def("ready", &KuplExecutor::ready)
        .def("reset", &KuplExecutor::reset);
}

} // namespace kupl