# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The BNN-PYNQ family: three topologies, three quantisations, three boards.

``tfc`` and ``lfc`` are MNIST MLPs and ``cnv`` is the CIFAR-10 convnet, each at
one or two of w1a1/w1a2/w2a2. Every one of them builds on the baseline
``AUP-ZU3_8GB``; ``cnv`` additionally builds on ``KV260_SOM`` and ``VCK190``,
which is where the other two shell flows get exercised.
"""

import os
import torch
from brevitas.export import export_qonnx
from lib.config import Config, Device
from lib.steps import STOCK, Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.insert_topk import InsertTopK
from qonnx.transformation.merge_onnx_models import MergeONNXModels
from qonnx.util.cleanup import cleanup as qonnx_cleanup

from benchmark import BenchmarkSpec
from boards.kv260 import build as kv260_build
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.util.basic import make_build_dir
from finn.util.pytorch import ToTensor


def _add_preproc(model, cfg):
    """Merge the ToTensor division onto the front, so the input is raw uint8.

    The BNN-PYNQ nets are trained on ToTensor-normalised images (raw uint8 over
    255). Folding that division into the inference graph is what lets the
    accelerator be handed camera or dataset bytes directly.
    """
    in_name = model.get_first_global_in()
    preproc_file = os.path.join(make_build_dir("bnn_preproc_"), "preproc.onnx")
    export_qonnx(
        ToTensor(), torch.randn(model.get_tensor_shape(in_name)), preproc_file, opset_version=13
    )
    qonnx_cleanup(preproc_file, out_file=preproc_file)
    preproc = ModelWrapper(preproc_file)
    preproc = preproc.transform(ConvertQONNXtoFINN())
    preproc = preproc.transform(InferShapes())
    preproc = preproc.transform(FoldConstants())
    model = model.transform(MergeONNXModels(preproc))
    model.set_tensor_datatype(model.get_first_global_in(), DataType["UINT8"])
    return model


def _add_postproc(model, cfg):
    """Return the predicted class rather than the raw N-class vector.

    The Brevitas BNN-PYNQ exports end at the final MatMul; convert_to_hw turns
    the appended TopK into an HWTopK node.
    """
    return model.transform(InsertTopK(k=1))


ADD_PREPROC = Step("step_add_preproc", _add_preproc)
ADD_POSTPROC = Step("step_add_postproc", _add_postproc)

#: Both steps run on the QONNX graph, so they go before the dialect conversion.
INJECTION = StepInjection(before={STOCK["step_qonnx_to_finn"]: (ADD_PREPROC, ADD_POSTPROC)})

#: The same, plus the KV260's own shell: FINN's generate-outputs phase leaves a
#: stitched IP and a driver, and the two steps after it wrap those in an overlay
#: with a cycle counter in it and stage the deployment the card is sent. Only
#: the board whose spec names this one gets them -- the preproc pair is about
#: the network, the shell is about the card it is wrapped in.
KV260_INJECTION = StepInjection(
    before=INJECTION.before,
    after={Phase.GENERATE_OUTPUTS: (kv260_build.HW_BUILD, kv260_build.SW_BUILD)},
)

#: Raw uint8 pixels, which is what each graph takes once the preproc is on:
#: MNIST for the two MLP topologies, CIFAR-10 for the convnet.
MNIST = uniform_frames((1, 28, 28), DataType["UINT8"], seed=0)
CIFAR10 = uniform_frames((3, 32, 32), DataType["UINT8"], seed=0)

BASELINE = Device(board="AUP-ZU3_8GB", clock_period_ns=10.0)


def _spec(
    model: str,
    frames,
    target_fps: int,
    device: Device = BASELINE,
    injection: StepInjection = INJECTION,
) -> BenchmarkSpec:
    name = model if device is BASELINE else "%s_%s" % (model, device.board)
    return BenchmarkSpec(
        name=name,
        onnx=lambda: ModelWrapper(suite_dir("models", "%s.onnx" % model)),
        config=Config(
            target_fps=target_fps,
            device=device,
            mlo=None,
            verification=frames,
        ),
        injection=injection,
    )


#: The baseline board builds every (topology, quantisation); correctness is
#: part-independent across the suite's UltraScale+ targets. The other two boards
#: build one representative each, for their distinct shell flow and fabric fit:
#: ``KV260_SOM`` the Zynq one and ``VCK190`` the Versal one.
SPECS = [
    _spec("tfc-w1a1", MNIST, 100_000),
    _spec("tfc-w1a2", MNIST, 100_000),
    _spec("tfc-w2a2", MNIST, 100_000),
    _spec("lfc-w1a1", MNIST, 20_000),
    _spec("lfc-w1a2", MNIST, 5_000),
    _spec("cnv-w1a1", CIFAR10, 2_000),
    _spec("cnv-w1a2", CIFAR10, 500),
    _spec("cnv-w2a2", CIFAR10, 500),
    _spec(
        "cnv-w1a2",
        CIFAR10,
        500,
        Device(board="KV260_SOM", clock_period_ns=10.0),
        injection=KV260_INJECTION,
    ),
    # 1,000 frames at 5.0 ns is the 200,000-cycle budget the baseline build
    # folded to at 500 and 10.0 ns, so this is that same design on the Versal
    # fabric: 25,748 LUT and 335 BRAM18 synthesised, against 899,840 LUT and
    # 1,934 BRAM18 on the xcvc1902. The two smaller parts are out for one
    # reason each -- ``KV260_SOM`` has only 288 BRAM18, which the 335 does not
    # fit even allowing for the two URAM the xck26 does place (the w1a2 pair
    # shows that trade saving 18), and ``AUP-ZU3_8GB`` takes it but is the
    # baseline, so the spec would be a second build of ``cnv-w2a2`` under
    # another name rather than a second board.
    _spec("cnv-w2a2", CIFAR10, 1_000, Device(board="VCK190", clock_period_ns=5.0)),
]
