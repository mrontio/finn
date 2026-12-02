# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""UNSW-NB15 intrusion-detection MLP, 2-bit weights and activations, on an AUP-ZU3.

The smallest network in the suite and the only one that needs nothing done to
it: the export already carries its preprocessing, its output is the single
intrusion bit, and its input datatype is annotated on the graph.
"""

from lib.config import Config, Device
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec

#: 593 padded-to-600 binary features, which the export annotates as BIPOLAR.
VERIFICATION = uniform_frames((600,), DataType["BIPOLAR"], seed=0)


SPEC = BenchmarkSpec(
    name="unsw_nb15-mlp-w2a2",
    onnx=lambda: ModelWrapper(suite_dir("models", "unsw_nb15-mlp-w2a2.onnx")),
    config=Config(
        target_fps=100_000,
        device=Device(board="AUP-ZU3_8GB", clock_period_ns=10.0),
        mlo=None,
        verification=VERIFICATION,
    ),
    # Nothing to inject: the default pipeline takes this model end to end.
)
