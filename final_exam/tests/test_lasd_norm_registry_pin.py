"""No-HC norm ablations must remain distinct from the HC/norm controls."""
import copy
import unittest

from final_exam.lasd_moe_registry_pin import (
    GRAPH_LAYER_POWER_MODEL_PIN, GRAPH_LAYER_POWER_NORM_MODEL_PIN,
    LASD_OP_VARIANTS_PIN, PE_HYPER_LASD_MODELS_PIN,
    lasd_moe_spec_pin, validate_lasd_moe_contract_pin,
)
from final_exam.run_pin import MODEL_NAMES_PIN, op_predictor_name_pin


class NoHCNormRegistryTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(dim=16, heads=2, encoder_layers=4, cross_layers=2,
                           decoder_layers=1, ffn_dim=32, dropout=0.)
        self.options = dict(aggregation_distance=3, hidden_dim=8, dropout=0.)
        self.downstream = GRAPH_LAYER_POWER_NORM_MODEL_PIN
        self.both = 'lasd_graph_layer_headwise_detach_pin_v_13'

    def test_downstream_changes_only_post_sum_normalization_from_v7(self):
        base = lasd_moe_spec_pin(GRAPH_LAYER_POWER_MODEL_PIN, self.options, self.config)
        norm = lasd_moe_spec_pin(self.downstream, self.options, self.config)
        expected = copy.deepcopy(base)
        expected.update(mode=self.downstream, version=13,
            decoder_input_normalization='layer_norm_after_residual_sum',
            decoder_input_norm=dict(normalized_shape=[16], epsilon=1e-5,
                                    elementwise_affine=True))
        self.assertEqual(norm, expected)
        self.assertNotIn(self.downstream, PE_HYPER_LASD_MODELS_PIN)
        self.assertNotIn('hyper_connection', norm)
        self.assertEqual(norm['attention_powers']['orders'], [1, 2, 3])
        self.assertTrue(norm['score_detach'])
        self.assertTrue(norm['hidden_state_detach'])
        self.assertFalse(norm['encoder_chain_detach'])
        self.assertFalse(norm['final_pe_residual_detach'])

    def test_both_stages_use_matching_no_hc_norm_readout(self):
        self.assertEqual(LASD_OP_VARIANTS_PIN[self.both],
                         (self.downstream, 'op_device_lasd_v_12'))
        spec = lasd_moe_spec_pin(self.both, self.options, self.config)
        self.assertEqual(spec['downstream_variant'], self.downstream)
        self.assertEqual(spec['op_predictor'], 'op_device_lasd_v_12')
        self.assertEqual(spec['op_predictor_training'], 'pretrain_then_freeze')
        self.assertNotIn('hyper_connection', spec)
        self.assertEqual(spec['decoder_input_norm']['normalized_shape'], [16])

    def test_saved_architecture_round_trip_and_rejection(self):
        for model in (self.downstream, self.both):
            with self.subTest(model=model):
                spec = lasd_moe_spec_pin(model, self.options, self.config)
                validate_lasd_moe_contract_pin(model, spec)
                validate_lasd_moe_contract_pin(model, spec, self.config, self.options)
                tampered = copy.deepcopy(spec)
                tampered['decoder_input_norm']['epsilon'] = 1e-3
                with self.assertRaises(ValueError):
                    validate_lasd_moe_contract_pin(model, tampered)
                tampered = copy.deepcopy(spec)
                tampered['hyper_connection'] = {'streams': 4}
                with self.assertRaises(ValueError):
                    validate_lasd_moe_contract_pin(model, tampered)

    def test_models_have_distinct_op_stage_identities(self):
        self.assertIn(self.downstream, MODEL_NAMES_PIN)
        self.assertIn(self.both, MODEL_NAMES_PIN)
        self.assertEqual(op_predictor_name_pin(self.downstream), 'device_op_predictor_pin')
        self.assertEqual(op_predictor_name_pin(self.both), 'device_op_lasd_v_12_predictor_pin')


if __name__ == '__main__':
    unittest.main()
