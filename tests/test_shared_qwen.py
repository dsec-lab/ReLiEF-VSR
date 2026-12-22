import unittest

import torch
from relief.study.multimodal import attach, label_logp, starts


class MultimodalScoring(unittest.TestCase):

    def test_window_rule(self):
        self.assertEqual(starts(2), (0, ))
        self.assertEqual(starts(16), (0, ))
        self.assertEqual(starts(46), (10, 20))

    def test_tiny_qwen_real_visual_forward_and_adapter_gradients(self):
        try:
            from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        except ImportError:
            self.skipTest('optional transformers with Qwen3-VL unavailable')
        cfg = Qwen3VLConfig(text_config=dict(vocab_size=64,
                                             hidden_size=32,
                                             intermediate_size=64,
                                             num_hidden_layers=2,
                                             num_attention_heads=2,
                                             num_key_value_heads=1,
                                             head_dim=16,
                                             rope_scaling={
                                                 'rope_type': 'default',
                                                 'mrope_section': [3, 3, 2]
                                             },
                                             bos_token_id=1,
                                             eos_token_id=2),
                            vision_config=dict(depth=1,
                                               hidden_size=32,
                                               out_hidden_size=32,
                                               num_heads=2,
                                               intermediate_size=64,
                                               deepstack_visual_indexes=[],
                                               patch_size=16,
                                               spatial_merge_size=2,
                                               temporal_patch_size=2,
                                               num_position_embeddings=16),
                            image_token_id=55,
                            vision_start_token_id=54,
                            vision_end_token_id=56,
                            video_token_id=57)
        net = Qwen3VLForConditionalGeneration(cfg).eval()
        trainable = attach(net)
        prefix = torch.tensor([[1, 54, 55, 56, 9]])
        inputs = dict(input_ids=prefix,
                      attention_mask=torch.ones_like(prefix),
                      pixel_values=torch.rand(4, 3 * 2 * 16 * 16),
                      image_grid_thw=torch.tensor([[1, 2, 2]]))
        ids = [10, 11]
        loss = -label_logp(net, inputs, ids)
        sequence = torch.cat([prefix, prefix.new_tensor([ids])], dim=1)
        all_logits = net(input_ids=sequence,
                         attention_mask=torch.ones_like(sequence),
                         pixel_values=inputs['pixel_values'],
                         image_grid_thw=inputs['image_grid_thw'],
                         use_cache=False).logits
        expected = -all_logits.log_softmax(-1)[0, [4, 5], ids].mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable.values()))
        self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
