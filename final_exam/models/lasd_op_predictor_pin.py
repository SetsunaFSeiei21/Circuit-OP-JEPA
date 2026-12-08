"""Device-to-pin adapter for the OP-only LASD v7/v9/v_12 implementations."""
from copy import deepcopy

from torch import nn

from final_exam.lasd_moe_registry_pin import LASD_OP_PREDICTOR_NAMES_PIN
from .op_gate_pin import DeviceOPPredictorPin
from .op_transfer_pin import _pin_prep, _config


class LASDDeviceOPPredictorPin(DeviceOPPredictorPin):
    """Reuse OP-test mathematics while accepting the downstream pin batches.

    The core sees only the original devices and design parameters. The wrapper
    adds no learned layers; its state is serialized exactly once under ``core``.
    """
    def __init__(self, name, config, prep, support, lasd_config=None):
        nn.Module.__init__(self)
        from final_exam.op_test.models import DeviceOPTestModel
        if name not in LASD_OP_PREDICTOR_NAMES_PIN:
            raise ValueError('LASD OP adapter requires a registered OP LASD architecture')
        self.model_name = name
        self.model_config = _config(config)
        self.core = DeviceOPTestModel(name, self.model_config, _pin_prep(prep), support, lasd_config)

    @property
    def encoder(self):
        return self.core.encoder

    @property
    def head(self):
        return self.core.head

    @property
    def support(self):
        return self.core.support

    @property
    def support_metadata(self):
        return self.core.support_metadata

    @property
    def op_names(self):
        return self.core.op_names

    @property
    def lasd_config(self):
        return self.core.lasd_config

    @property
    def architecture_contract(self):
        return self.core.architecture_contract

    def topology_mask(self, batch):
        return self.core.topology_mask(batch)

    def forward(self, batch, *, return_scores=False):
        from final_exam.op_gate_data_pin import device_input_pin
        return self.core(device_input_pin(batch), return_scores=return_scores)

    def predict_devices(self, batch):
        return self.forward(batch)


def describe_lasd_op_predictor_pin(model):
    return dict(kind='lasd_device_op_predictor_pin', model_name=model.model_name,
                model_config=deepcopy(model.model_config), support=deepcopy(model.support),
                lasd_config=deepcopy(model.lasd_config), architecture=model.architecture_contract)


def rebuild_lasd_op_predictor_pin(recipe, config, prep):
    model = LASDDeviceOPPredictorPin(recipe['model_name'], recipe['model_config'], prep,
                                   recipe['support'], recipe['lasd_config'])
    if model.architecture_contract != recipe['architecture']:
        raise ValueError('Saved OP LASD architecture disagrees with configuration')
    return model
