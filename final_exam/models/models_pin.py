"""Explicit pin-level baseline factories; device-only factories remain unchanged."""
import torch
from experiments.op_transfer.models import ReadoutModel
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from .common import model_config
from .common_pin import MLPPin,design_input_pin
from .graph_pin import GATEncoderPin,MeanReadoutPin,DeepGENEncoderPin,DeepGENReadoutPin
from .accformer_pin import ACCFormerEncoderPin,ACCFormerDecoderPin
from .multi_norm_pin import (MultiACCFormerEncoderPin,MultiACCFormerDecoderPin,
                             MultiDeepGENEncoderPin,MultiDeepGENReadoutPin)
from .gtn_pin import GTNEncoderPin,GTNDecoderPin
from .zerosim_pin import ZeroSimEncoderPin,make_decoder_pin

TORCH_BASELINES_PIN=('mlp_pin','gat_pin','deepgen_supervised_pin','deepgen_op_pretrained_pin',
                     'gtn_pin','zerosim_supervised_pin','accformer_pin',
                     'multi_accformer_pin','multi_deepgen_supervised_pin',*ACCFORMER_LASD_PIN)


def require_pin_preprocessing(prep):
    if prep.get('granularity')!='pin' or prep.get('pin_vocab')!=prep.get('device_vocab'):
        raise ValueError('Pin model factories require saved pin preprocessing and pin vocabulary')


class PinReadoutModel(ReadoutModel):
    """The architecture's own readout consumes graph+pin memory."""
    def memory(self,batch):
        inputs=design_input_pin(batch)
        if self.frozen:
            with torch.no_grad():
                return self.encoder(inputs)
        return self.encoder(inputs)


class ACCFormerLASDReadoutPin(PinReadoutModel):
    """Expose optional routing diagnostics without changing the training API."""
    @property
    def architecture_contract(self):
        return self.encoder.architecture_contract

    def memory(self, batch, *, return_scores=False):
        if not return_scores:
            return super().memory(batch)
        return self.encoder(design_input_pin(batch), return_scores=True)

    def forward(self, batch, *, return_scores=False):
        if not return_scores:
            return super().forward(batch)
        memory, padding, info = self.memory(batch, return_scores=True)
        return self.decoder(memory, padding), info


def build_encoder_pin(name,config,prep,*,lasd_moe_config=None):
    require_pin_preprocessing(prep)
    if name in ACCFORMER_LASD_PIN:
        from .accformer_lasd_pin import ACCFormerLASDEncoderPin
        base, _ = ACCFORMER_LASD_PIN[name]
        return ACCFormerLASDEncoderPin(name, build_encoder_pin(base,config,prep), lasd_moe_config)
    factories={'gat_pin':GATEncoderPin,'deepgen_supervised_pin':DeepGENEncoderPin,
        'deepgen_op_pretrained_pin':DeepGENEncoderPin,'gtn_pin':GTNEncoderPin,
        'zerosim_supervised_pin':ZeroSimEncoderPin,'accformer_pin':ACCFormerEncoderPin,
        'multi_accformer_pin':MultiACCFormerEncoderPin,
        'multi_deepgen_supervised_pin':MultiDeepGENEncoderPin}
    if name not in factories:
        raise ValueError(f'{name!r} is not a pin graph encoder')
    return factories[name](config,prep)


def build_decoder_pin(name,config,prep):
    require_pin_preprocessing(prep)
    if name in ACCFORMER_LASD_PIN:
        name = ACCFORMER_LASD_PIN[name][0]
    cfg=model_config(config)
    count=len(prep['feature_spec']['metric_names'])
    if name=='zerosim_supervised_pin':
        return make_decoder_pin(cfg,prep)
    factories={'gat_pin':MeanReadoutPin,'deepgen_supervised_pin':DeepGENReadoutPin,
        'deepgen_op_pretrained_pin':DeepGENReadoutPin,'gtn_pin':GTNDecoderPin,
        'accformer_pin':ACCFormerDecoderPin,'multi_accformer_pin':MultiACCFormerDecoderPin,
        'multi_deepgen_supervised_pin':MultiDeepGENReadoutPin}
    if name not in factories:
        raise ValueError(f'{name!r} is not a pin graph decoder')
    return factories[name](cfg,count)


def build_model_pin(name,config,prep,*,lasd_moe_config=None):
    require_pin_preprocessing(prep)
    if name=='mlp_pin':
        return MLPPin(config,prep)
    if name not in TORCH_BASELINES_PIN:
        raise ValueError(f'Unknown pin Torch baseline {name!r}')
    if name in ACCFORMER_LASD_PIN:
        from .accformer_lasd_pin import ACCFormerLASDEncoderPin
        # Initialize both native modules first for seed-matched comparisons.
        base, _ = ACCFORMER_LASD_PIN[name]
        encoder = build_encoder_pin(base,config,prep)
        decoder = build_decoder_pin(base,config,prep)
        return ACCFormerLASDReadoutPin(ACCFormerLASDEncoderPin(name,encoder,lasd_moe_config),decoder)
    return PinReadoutModel(build_encoder_pin(name,config,prep),build_decoder_pin(name,config,prep))


def prepare_model_pin(model,ctx,options=None,*,splits=('train','val')):
    modules=[module for module in model.modules() if hasattr(module,'prepare_resident_pin')]
    for split in splits:
        if modules and ctx.rows[split]:
            store=ctx.cache(split,op=False)
            for module in modules:
                module.prepare_resident_pin(store)
    return model
