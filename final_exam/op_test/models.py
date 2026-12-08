"""Device-level DC OP baselines and LASD v7/v9/v_12 fusion mechanisms.

Only topology and design parameters enter the encoder. Measured OP is a target,
never an input. All models retain the ordinary per-device OP MLP; no
metric-query decoder or downstream performance predictor is constructed here.
"""
from copy import deepcopy

import torch
from torch import nn

from device_jepa.model import ModelConfig
from experiments.op_transfer.models import OPPredictor, design_encoder, design_input
from final_exam.lasd_moe_registry_pin import lasd_moe_settings_pin, lasd_moe_spec_pin
from final_exam.models.attention_power_score_pin import AttentionPowerScoreExtractorPin
from final_exam.models.global_score_pin import GlobalScoreStatisticsPin
from final_exam.models.graph_layer_score_pin import MultiOrderGraphLayerScoreRouterPin
from final_exam.models.hyper_connection_pin import HyperConnectionPEBlockPin
from final_exam.models.lasd_moe_pin import _fuse_pe_memories_pin, score_dynamics_pin


MODEL_NAMES = ('op_device_baseline', 'op_device_lasd_v7', 'op_device_lasd_v9',
               'op_device_lasd_v_12')
_PERFORMANCE_VARIANTS = {
    'op_device_lasd_v7': 'lasd_graph_layer_headwise_detach_pin_v7',
    'op_device_lasd_v9': 'lasd_graph_layer_headwise_detach_pin_v9',
    'op_device_lasd_v_12': 'lasd_graph_layer_headwise_detach_pin_v_12',
}


class DeviceOPTestModel(OPPredictor):
    """An original-device OP predictor with optional PE-only LASD readout.

    ``forward(batch)`` returns normalized predictions and topology-derived
    support, both [B,D,F]. ``return_scores=True`` additionally returns the
    diagnostic dictionary (which the caller must detach before saving).
    """

    def __init__(self, name, model_config, preprocessing, support, lasd_config=None):
        if name not in MODEL_NAMES:
            raise ValueError(f'Unknown OP-test model: {name}')
        if preprocessing.get('granularity') == 'pin' or 'device_preprocessing' in preprocessing:
            raise ValueError('OP-test models require original device preprocessing, not pin expansion')
        cfg = model_config if isinstance(model_config, ModelConfig) else ModelConfig(**model_config)
        # Initialize the original encoder AND head before any LASD modules. A
        # matched seed therefore gives all common parameters identical values.
        super().__init__(design_encoder(cfg, preprocessing), preprocessing, support)
        self.model_name = name
        self.model_config = cfg.to_dict()
        self.lasd_config = lasd_moe_settings_pin(lasd_config)
        self.final_graph_encoder = None
        self.decoder_input_norm = None
        self.layer_fusion = None
        common = dict(model=name, task='dc_operating_point', granularity='device',
            inputs='topology_and_design_parameters_only', requires_measured_op=False,
            output_fields=self.op_names[:], output_units='saved_normalized_op',
            output_head='shared_per_device_linear_gelu_linear',
            encoder_layers=cfg.encoder_layers, structure_layers=cfg.encoder_layers-cfg.cross_layers,
            fusion_layers=cfg.cross_layers, feature_dim=cfg.dim, heads=cfg.heads,
            node_order='unchanged_graph_token_then_sorted_device_id',
            graph_token='included_in_encoder_excluded_from_op_outputs')
        if name == 'op_device_baseline':
            self._architecture = dict(**common, version=1, readout='last_pe_memory',
                score_branch=False, final_encoder_layers=0)
            return

        source = _PERFORMANCE_VARIANTS[name]
        spec = lasd_moe_spec_pin(source, self.lasd_config, self.model_config)
        self.score_extractor = AttentionPowerScoreExtractorPin(
            spec['aggregation_distance'], self.lasd_config['score_chunk_size'],
            self.lasd_config['checkpoint_scores'])
        self.global_scores = GlobalScoreStatisticsPin(spec['global_context']['epsilon'])
        self.layer_fusion = MultiOrderGraphLayerScoreRouterPin(
            spec['input_dim'], cfg, distance=spec['aggregation_distance'],
            hidden_dim=self.lasd_config['hidden_dim'], dropout=self.lasd_config['dropout'])
        if 'hyper_connection' in spec:
            streams = spec['hyper_connection']['streams']
            self.encoder.fusion_blocks = nn.ModuleList(
                HyperConnectionPEBlockPin(block, streams, index)
                for index, block in enumerate(self.encoder.fusion_blocks))
            spec['hyper_connection'].update(scope='op_predictor_pe_only',
                sublayers=['self_attention', 'design_parameter_cross_attention', 'ffn'])
        if 'decoder_input_norm' in spec:
            self.decoder_input_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
        # Keep the inherited mathematical contract, while removing assertions
        # that only describe the performance model from which it was adapted.
        spec.pop('op_predictor')
        spec.pop('decoder_layers')
        spec.update(common)
        spec.update(mode=name, source_lasd_variant=source, score_branch=True,
            decoder='original_shared_per_device_op_mlp', residual_position='op_mlp_input',
            graph_token='included_in_paths_statistics_and_fusion_excluded_from_op_outputs')
        self._architecture = spec

    @property
    def architecture_contract(self):
        return deepcopy(self._architecture)

    def _routing_features(self, scores, valid):
        features, differences = score_dynamics_pin(scores)
        context, statistics, global_differences = self.global_scores(scores, valid)
        combined = torch.cat((features, context[:, None].expand(-1, scores.size(1), -1)), -1)
        combined = combined.masked_fill(~valid.unsqueeze(-1), 0.)
        return combined, differences, dict(node_score_features=features,
            global_score_features=context, global_statistics=statistics,
            global_differences=global_differences)

    def memory(self, batch, *, return_scores=False):
        inputs = design_input(batch)
        if self.layer_fusion is None:
            memory, padding = self.encoder(inputs)
            return (memory, padding, {'valid': ~padding}) if return_scores else (memory, padding)

        observed = []

        def observe(index, attention, hidden, mask, valid):
            if index != len(observed):
                raise ValueError('OP LASD requires unchanged PE order')
            observed.append(self.score_extractor(attention, hidden, mask, valid))

        memories, padding, masks = self.encoder.forward_fusion_memories(
            inputs, attention_observer=observe, return_self_masks=True)
        if len(memories) != len(observed) or len(memories) != self.model_config['cross_layers']:
            raise ValueError('OP LASD requires one attention score and memory per PE')
        if any(memory.shape != memories[0].shape for memory in memories):
            raise ValueError('OP LASD PE memories must preserve node shape and order')
        valid = ~padding
        power_scores = torch.stack(observed, dim=3)  # B,N,K,L,H,2
        features, differences, contexts = zip(*(
            self._routing_features(scores, valid) for scores in power_scores.unbind(2)))
        score_features = torch.stack(features, dim=2)  # B,N,K,10LH
        logits, routing = self.layer_fusion(score_features.detach(), valid, masks[0],
                                           return_context=return_scores)
        # Only the readout copies detach. The encoder chain and last-PE residual
        # remain live, including every earlier PE through sequential propagation.
        fused, weights = _fuse_pe_memories_pin(
            tuple(memory.detach() for memory in memories), logits, padding)
        memory = memories[-1] + fused
        if self.decoder_input_norm is not None:
            memory = self.decoder_input_norm(memory).masked_fill(padding.unsqueeze(-1), 0.)
        if not return_scores:
            return memory, padding
        return memory, padding, dict(valid=valid, scores=power_scores[:, :, 0],
            differences=differences[0], score_features=score_features, layer_weights=weights,
            power_scores=power_scores, power_differences=torch.stack(differences, dim=2),
            power_global_statistics=torch.stack([item['global_statistics'] for item in contexts], 1),
            power_global_differences=torch.stack([item['global_differences'] for item in contexts], 1),
            **contexts[0], **routing)

    def forward(self, batch, *, return_scores=False):
        result = self.memory(batch, return_scores=return_scores)
        memory, padding = result[:2]
        prediction = self.head(memory[:, 1:])
        supported = self.topology_mask(batch) & ~padding[:, 1:].unsqueeze(-1)
        prediction = torch.where(supported, prediction, 0.)
        return (prediction, supported, result[2]) if return_scores else (prediction, supported)

    def predict_devices(self, batch):
        return self.forward(batch)


def build_model(name, model_config, preprocessing, support, lasd_config=None):
    """Build/rebuild one OP predictor; callers load its saved state_dict directly."""
    return DeviceOPTestModel(name, model_config, preprocessing, support, lasd_config)
