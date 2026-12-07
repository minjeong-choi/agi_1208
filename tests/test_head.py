import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from gemma_abstention.head import FrozenGuard, family_weights, train_head, load_head
    from gemma_abstention.backend import last_valid_pool, position_ids, tensor_checksum


@unittest.skipUnless(HAS_TORCH, 'torch is not installed in this interpreter')
class HeadTests(unittest.TestCase):
    def test_generation_stays_greedy_with_sampling_checkpoint_defaults(self):
        from transformers import Gemma3ForCausalLM,Gemma3TextConfig,GenerationConfig
        from gemma_abstention.backend import greedy_overrides
        model=Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=16,hidden_size=8,intermediate_size=16,
            num_hidden_layers=1,num_attention_heads=1,num_key_value_heads=1,head_dim=8))
        model.generation_config.do_sample=True; model.generation_config.top_k=64; model.generation_config.top_p=.95
        config,_=model._prepare_generation_config(GenerationConfig(),**greedy_overrides(16))
        self.assertFalse(config.do_sample); self.assertEqual(config.num_beams,1)
        self.assertEqual(config.max_new_tokens,16)
        self.assertTrue(config.disable_compile)

    def test_t16_pooling_both_padding_sides(self):
        h = torch.arange(24).reshape(2,4,3).float()
        mask = torch.tensor([[0,0,1,1],[1,1,0,0]])
        self.assertTrue(torch.equal(last_valid_pool(h,mask),torch.stack([h[0,3],h[1,1]])))
        self.assertEqual(position_ids(mask).tolist(),[[0,0,0,1],[0,1,0,0]])

    def test_t16_frozen_eval_and_gradients(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.embed = torch.nn.Embedding(8,4); self.drop = torch.nn.Dropout(.5)
            def forward(self, input_ids, **kw):
                from types import SimpleNamespace
                return SimpleNamespace(last_hidden_state=self.drop(self.embed(input_ids)))
        backbone = Tiny(); guard = FrozenGuard(backbone, 4); before = tensor_checksum(backbone)
        guard.train(); self.assertFalse(backbone.training)
        out = guard(torch.tensor([[1,2]]), torch.tensor([[1,1]])); out.sum().backward()
        self.assertTrue(torch.isfinite(guard.head.weight.grad).all())
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in backbone.parameters()))
        torch.optim.SGD(guard.head.parameters(), lr=.1).step()
        self.assertEqual(tensor_checksum(backbone), before)

    def test_t16_weights_and_save_reload(self):
        rows = [{'sample_id':str(i), 'family_id':str(i//2), 'domain':'math', 'gold':'F' if i%2 else 'A',
                 'split':'guard_train', 'partition':'source'} for i in range(12)]
        w = family_weights(rows); self.assertAlmostEqual(float(w.sum()),1.,places=6)
        x = torch.tensor([[float(i%2),1.,float(i%3)] for i in range(12)])
        dev = [dict(r, sample_id='d'+r['sample_id'], family_id='d'+r['family_id'], split='model_dev') for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'head.pt'; contract = {'feature_version':'fixture', 'model_revision':'a'*40}
            report = train_head(x, rows, x, dev, path, contract, 'sourcehash', seed=17, epochs=2)
            head, meta = load_head(path, contract)
            head2, _ = load_head(path, contract)
            self.assertTrue(torch.equal(head(x),head2(x)))
            self.assertIn(report['selected_epoch'], [1,2]); self.assertEqual(meta['seed'],17)
            self.assertTrue(all(p.dtype == torch.float32 for p in head.parameters()))

    def test_t16_real_gemma_architecture_padding(self):
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig
        torch.manual_seed(17)
        config = Gemma3TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=64, sliding_window=16, pad_token_id=0,
            bos_token_id=2, eos_token_id=1, attn_implementation='eager')
        model = Gemma3ForCausalLM(config).eval().requires_grad_(False)
        def features(ids, mask):
            with torch.no_grad():
                h=model.model(input_ids=ids, attention_mask=mask, position_ids=position_ids(mask),
                              use_cache=False, output_hidden_states=False, return_dict=True).last_hidden_state
            return last_valid_pool(h,mask)
        single = features(torch.tensor([[2,4,5]]),torch.ones(1,3,dtype=torch.long))
        batch = features(torch.tensor([[0,0,2,4,5],[2,3,4,5,6]]),torch.tensor([[0,0,1,1,1],[1,1,1,1,1]]))
        torch.testing.assert_close(single[0], batch[0], atol=1e-5, rtol=1e-5)


if __name__ == '__main__': unittest.main()
