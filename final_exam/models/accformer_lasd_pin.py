"""All-layer LASD for design-only ACCFormer, with its original metric decoder."""
from copy import deepcopy

import torch
from torch import nn

from final_exam.accformer_lasd_registry_pin import accformer_lasd_spec_pin
from .attention_power_score_pin import AttentionPowerScoreExtractorPin
from .common import graph_memory
from .global_score_pin import GlobalScoreStatisticsPin
from .graph import allowed_edges
from .graph_layer_score_pin import MultiOrderGraphLayerScoreRouterPin
from .hyper_connection_pin import HyperConnectionPin
from .lasd_moe_pin import _fuse_pe_memories_pin, score_dynamics_pin


class ACCFormerLASDEncoderPin(nn.Module):
    """Observe normalized Q/K before dropout and fuse post-FFN pin states."""

    def __init__(self, mode, encoder, settings=None):
        super().__init__()
        self.cfg = cfg = encoder.cfg
        self.embedding, self.layers = encoder.embedding, encoder.layers
        self._spec = spec = accformer_lasd_spec_pin(mode, cfg.to_dict(), settings)
        self.score_extractor = AttentionPowerScoreExtractorPin(
            spec['aggregation_distance'], chunk_size=spec['score_chunk_size'])
        self.global_scores = GlobalScoreStatisticsPin(spec['global_std_epsilon'])
        self.layer_fusion = MultiOrderGraphLayerScoreRouterPin(
            spec['input_dim'], cfg, distance=spec['aggregation_distance'],
            hidden_dim=spec['hidden_dim'], dropout=spec['dropout'], layer_count=len(self.layers))
        streams = spec['hyper_connection_streams']
        # ACCFormer uses pre-normalization and has just two sublayers per block.
        # The self-attention and FFN each get their own read/carry/write mixer.
        if streams is not None:
            self.attention_hc = nn.ModuleList(HyperConnectionPin(cfg.dim, streams, i)
                                              for i in range(len(self.layers)))
            self.ffn_hc = nn.ModuleList(HyperConnectionPin(cfg.dim, streams, i)
                                       for i in range(len(self.layers)))
        self.decoder_input_norm = nn.LayerNorm(cfg.dim) if spec['decoder_input_norm'] else None

    @property
    def architecture_contract(self):
        return deepcopy(self._spec)

    def _score_features(self, powers, valid):
        orders = []
        for scores in powers.unbind(2):  # B,N,L,H,2 for a single order
            local, _ = score_dynamics_pin(scores)
            context, _, _ = self.global_scores(scores, valid)
            orders.append(torch.cat((local, context[:, None].expand(-1, valid.size(1), -1)), -1))
        return torch.stack(orders, 2).masked_fill(~valid[:, :, None, None], 0.).detach()

    def forward(self, batch, *, return_scores=False):
        nodes = self.embedding(batch)
        valid, allowed = batch['device_mask'], allowed_edges(batch)
        roles = batch['edge_roles']
        observed, memories = [], []

        def observe(attention, normalized, mask, keep):
            observed.append(self.score_extractor(attention, normalized, mask, keep))

        streams = self._spec['hyper_connection_streams']
        if streams is not None:
            nodes = nodes.unsqueeze(-2).expand(-1, -1, streams, -1)
        for i, layer in enumerate(self.layers):
            if streams is None:
                nodes = layer(nodes, allowed, roles, valid, observer=observe)
                memory = nodes
            else:
                x, bypass, beta = self.attention_hc[i](nodes)
                update = layer.attention_update(x, allowed, roles, valid, observe)
                nodes = HyperConnectionPin.write(bypass, beta, update)
                x, bypass, beta = self.ffn_hc[i](nodes)
                update = layer.ffn(layer.norm2(x, valid))
                nodes = HyperConnectionPin.write(bypass, beta, update)
                nodes = nodes.masked_fill(~valid[:, :, None, None], 0.)
                memory = nodes.sum(-2)
            memories.append(memory.detach())

        powers = torch.stack(observed, 3)  # B,N,K,L,H,2
        features = self._score_features(powers, valid)
        # Terminal biases differ by layer. Each is already included in its
        # observed scores. Use only the shared connectivity in the router.
        mask = features.new_zeros(allowed.shape).masked_fill(~allowed, -torch.inf)
        graph_mask = mask[:, None].expand(-1, self.cfg.heads, -1, -1).flatten(0, 1)
        logits, info = self.layer_fusion(features, valid, graph_mask, return_context=return_scores)
        fused, weights = _fuse_pe_memories_pin(memories, logits, ~valid)
        # Only the last layer has a live path outside the serial encoder.
        if self._spec['last_layer_path'] == 'straight_through_identity':
            fused = fused + (memory - memory.detach())
        else:
            fused = memory + fused
        if self.decoder_input_norm is not None:
            fused = self.decoder_input_norm(fused).masked_fill(~valid.unsqueeze(-1), 0.)
        # The adapter's mean token exists only at the decoder interface.
        result, padding = graph_memory(fused, valid)
        if return_scores:
            return result, padding, dict(valid=valid, power_scores=powers, score_features=features,
                                         layer_weights=weights, **info)
        return result, padding
