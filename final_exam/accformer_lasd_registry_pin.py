"""Torch-free identities for supervised ACCFormer with all-layer LASD."""
from final_exam.lasd_moe_registry_pin import lasd_moe_settings_pin


ACCFORMER_LASD_PIN = {
    f'{base}_v{version}': (base, version)
    for base in ('accformer_pin', 'multi_accformer_pin')
    for version in (2, 3, 4)
}


def accformer_lasd_spec_pin(mode, model, settings=None):
    """Describe the forward and backward paths, even if state shapes coincide."""
    base, version = ACCFORMER_LASD_PIN[mode]
    opts = lasd_moe_settings_pin(settings)
    layers, heads = model['encoder_layers'], model['heads']
    return dict(
        mode=mode, version=version, base_model=base, requires_op=False,
        normalization='layer_norm' if base == 'multi_accformer_pin' else 'masked_batch_norm',
        encoder_layers=layers, heads=heads, dim=model['dim'], decoder_layers=model['decoder_layers'],
        attention_scope='all_encoder_self_attention_before_dropout',
        graph_token_in_scores=False, score_detach=True, fusion_memory_detach=True,
        aggregation_distance=opts.get('aggregation_distance', 2),
        global_std_epsilon=opts.get('global_std_epsilon', 1e-8),
        score_chunk_size=opts['score_chunk_size'], input_dim=10 * layers * heads,
        hidden_dim=opts['hidden_dim'], dropout=opts['dropout'],
        model_dropout=model['dropout'], router_ffn_dim=model['ffn_dim'], router_mask='topology_and_self',
        layer_weight_axes='B,N,H,L', softmax_axis='encoder_depth',
        hyper_connection_streams=opts.get('hyper_connection_streams', 4) if version == 3 else None,
        decoder_input_norm=version == 3,
        last_layer_path='straight_through_identity' if version == 4 else 'residual_add')
