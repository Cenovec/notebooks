"""Runs a notebook's definition cells (the ones tagged `defs`) into a namespace, so the tests exercise the notebook's own
code and not a copy of it. Training cells carry no such tag and are not run."""
import json
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def load_namespace(notebook):
    cells = json.loads((ROOT / notebook).read_text())["cells"]
    ns = {"SMOKE": False, "__name__": f"nb_{pathlib.Path(notebook).stem}"}
    for cell in cells:
        if cell["cell_type"] == "code" and "defs" in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), f"{notebook}:cell", "exec"), ns)
    return ns


def code_of(notebook, tag_name):
    """The source of the first code cell whose tags include `tag_name`."""
    cells = json.loads((ROOT / notebook).read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code" and tag_name in cell["metadata"].get("tags", []):
            return "".join(cell["source"])
    raise KeyError(tag_name)


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def load_flat(module, flat):
    """Copies a flat parameter list in the lab's layout (per layer: weights out x in, row-major, then biases) into a
    torch module (float64)."""
    flat = torch.as_tensor(np.asarray(flat), dtype=torch.float64)
    module.double()
    i = 0
    for p in module.parameters():
        n = p.numel()
        p.data.copy_(flat[i : i + n].reshape(p.shape))
        i += n
    assert i == flat.numel(), "parameter count differs from the fixture's"
    return module


def flat_grad(module):
    return torch.cat([p.grad.reshape(-1) for p in module.parameters()]).numpy()
