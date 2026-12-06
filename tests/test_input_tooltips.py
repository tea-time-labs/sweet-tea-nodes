"""Verify every exported Sweet Tea node defines valid ComfyUI INPUT_TYPES tooltips."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_sweet_tea_nodes_tooltip_audit"

EXPECTED_BUNDLED_NODES = {
    "SweetTeaPreviewImage",
    "SweetTeaPreviewVideo",
    "SweetTeaPreviewVideoFromImages",
    "SweetTeaExecutionReceipt",
    "UltimateSDUpscalePoseTiled",
    "STKrea2UltimateUpscale",
    "STKrea2GuidedUpscale",
    "WanVaceToVideoCapsInpaint",
    "WanVaceToVideoHybridSubjectSwap",
}


def _passthrough_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _install_runtime_stubs(monkeypatch) -> None:
    comfy = types.ModuleType("comfy")
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_management = types.ModuleType("comfy.model_management")
    comfy_latents = types.ModuleType("comfy.latent_formats")
    comfy_samplers = types.ModuleType("comfy.samplers")
    comfy_samplers.KSampler = types.SimpleNamespace(
        SAMPLERS=["euler", "dpmpp_2m"],
        SCHEDULERS=["normal", "simple", "karras"],
    )
    comfy.utils = comfy_utils
    comfy.model_management = comfy_management
    comfy.latent_formats = comfy_latents
    comfy.samplers = comfy_samplers

    nodes = types.ModuleType("nodes")
    nodes.MAX_RESOLUTION = 16384
    nodes.NODE_CLASS_MAPPINGS = {}
    nodes.common_ksampler = lambda *args, **kwargs: None

    node_helpers = types.ModuleType("node_helpers")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_temp_directory = lambda: "/tmp"

    stubs = {
        "comfy": comfy,
        "comfy.utils": comfy_utils,
        "comfy.model_management": comfy_management,
        "comfy.latent_formats": comfy_latents,
        "comfy.samplers": comfy_samplers,
        "nodes": nodes,
        "node_helpers": node_helpers,
        "folder_paths": folder_paths,
    }

    # Only stub optional heavy deps if absent locally; CI runs with real torch/numpy.
    if importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        torch_nn = types.ModuleType("torch.nn")
        torch_nn_f = types.ModuleType("torch.nn.functional")
        torch_mod.Tensor = object
        torch_mod.device = object
        torch_mod.no_grad = _passthrough_decorator
        torch_mod.inference_mode = _passthrough_decorator
        torch_mod.nn = torch_nn
        torch_nn.functional = torch_nn_f
        stubs.update(
            {
                "torch": torch_mod,
                "torch.nn": torch_nn,
                "torch.nn.functional": torch_nn_f,
            }
        )

    if importlib.util.find_spec("numpy") is None:
        stubs["numpy"] = types.ModuleType("numpy")

    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def node_pack(monkeypatch):
    _install_runtime_stubs(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = package
    try:
        spec.loader.exec_module(package)
        yield package
    finally:
        for mod_name in list(sys.modules):
            if mod_name == PACKAGE_NAME or mod_name.startswith(f"{PACKAGE_NAME}."):
                sys.modules.pop(mod_name, None)


def _is_valid_input_type(type_or_choices: object) -> bool:
    if isinstance(type_or_choices, str):
        return bool(type_or_choices.strip())
    if isinstance(type_or_choices, (list, tuple)) and len(type_or_choices) > 0:
        return all(
            isinstance(choice, (str, int, float, bool))
            and (not isinstance(choice, str) or bool(choice.strip()))
            for choice in type_or_choices
        )
    return False


def test_all_exported_nodes_define_non_empty_input_tooltips(node_pack):
    mappings = node_pack.NODE_CLASS_MAPPINGS

    assert isinstance(mappings, dict) and mappings
    missing_nodes = EXPECTED_BUNDLED_NODES - set(mappings.keys())
    assert not missing_nodes, f"Missing expected bundled nodes: {sorted(missing_nodes)}"

    checked_inputs = 0
    for node_name, node_cls in mappings.items():
        schema = node_cls.INPUT_TYPES()
        assert isinstance(schema, dict), f"{node_name}.INPUT_TYPES() must return a dict"

        node_input_count = 0
        for section in ("required", "optional"):
            entries = schema.get(section)
            if entries is None:
                continue
            assert isinstance(entries, dict), f"{node_name}.{section} must be a dict"
            for input_name, spec in entries.items():
                node_input_count += 1
                checked_inputs += 1
                assert isinstance(spec, tuple) and len(spec) == 2, (
                    f"{node_name}.{section}.{input_name} must be a (type_or_choices, config) 2-tuple"
                )
                type_or_choices, config = spec
                assert _is_valid_input_type(type_or_choices), (
                    f"{node_name}.{section}.{input_name} has invalid ComfyUI input type: {type_or_choices!r}"
                )
                assert isinstance(config, dict), (
                    f"{node_name}.{section}.{input_name} config must be a dict"
                )
                tooltip = config.get("tooltip")
                assert isinstance(tooltip, str) and tooltip.strip(), (
                    f"{node_name}.{section}.{input_name} must define a non-empty string tooltip"
                )
                assert tooltip == tooltip.strip(), (
                    f"{node_name}.{section}.{input_name} tooltip must not have leading/trailing whitespace"
                )
                assert "\n" not in tooltip and "\r" not in tooltip, (
                    f"{node_name}.{section}.{input_name} tooltip must be single-line plain text"
                )

        assert node_input_count > 0, f"{node_name} exposes no required or optional inputs"

    assert checked_inputs > 0


def test_hidden_inputs_are_preserved_untouched(node_pack):
    preview_image = node_pack.NODE_CLASS_MAPPINGS["SweetTeaPreviewImage"]
    schema = preview_image.INPUT_TYPES()
    assert schema.get("hidden") == {"unique_id": "UNIQUE_ID"}
