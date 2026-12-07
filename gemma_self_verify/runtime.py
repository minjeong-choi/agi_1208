"""Frozen Gemma 3 4B FP32/eager runtime for self-verification CoT + single-forward-pass logit probes."""
import copy
import os
import time
from pathlib import Path

from gemma_abstention.backend import HFBackend, greedy_overrides
from gemma_abstention.contracts import require
from gemma_input_planning.core import decode_completion


class SelfVerifyRuntime:
    def __init__(self, config):
        self.config = config
        spec = config['models']['M']
        root = Path(spec['local_path']).resolve()
        require(root.exists(), 'model snapshot path does not exist')
        cache_root = os.environ.get('MODEL_CACHE_ROOT')
        if cache_root:
            allowed = Path(cache_root).resolve()
            require(root.is_relative_to(allowed), 'model snapshot outside MODEL_CACHE_ROOT')
            for path in root.glob('*.safetensors'):
                require(path.resolve().is_relative_to(allowed), 'model blob outside MODEL_CACHE_ROOT')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
        os.environ['CUDA_CACHE_DISABLE'] = '1'
        started = time.perf_counter()
        self.backend = HFBackend(copy.deepcopy(config))
        self.backend.activate('M')
        self.load_seconds = time.perf_counter() - started
        tok = self.backend.tokenizer

        def single_id(s):
            ids = tok.encode(s, add_special_tokens=False)
            require(len(ids) == 1, f'expected single token for {s!r}, got {ids}')
            return ids[0]

        self.yes_ids = sorted({single_id(s) for s in ['YES', 'Yes', 'yes', ' YES']})
        self.no_ids = sorted({single_id(s) for s in ['NO', 'No', 'no', ' NO']})
        self.letter_space_ids = {k: single_id(' ' + k) for k in 'ABCDEF'}
        self.letter_bare_ids = {k: single_id(k) for k in 'ABCDEF'}

        import torch, transformers, tokenizers
        self.observed = self.backend.observed['M']
        self.environment = {
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'tokenizers': tokenizers.__version__,
            'cuda': torch.version.cuda,
            'visible_device': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'gpu_name': torch.cuda.get_device_name(0),
            'load_seconds': self.load_seconds,
            'weights_updated': False,
            'model_downloads': False,
            'yes_ids': self.yes_ids,
            'no_ids': self.no_ids,
            'letter_space_ids': self.letter_space_ids,
        }

    def render(self, prompt, assistant_prefix=''):
        rendered = self.backend.render(prompt)
        return rendered + assistant_prefix if assistant_prefix else rendered

    def prepare(self, rendered, budget):
        start = time.perf_counter()
        count = self.backend.token_count(rendered)
        context = self.backend.model.config.max_position_embeddings
        cap = self.config['m_cap']
        return {
            'rendered': rendered,
            'input_tokens': count,
            'fits': count <= cap and count + budget <= context,
            'context_limit': context,
            'prepare_latency_s': time.perf_counter() - start,
        }

    def generate_cot(self, prepared, budget):
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
        call_started = time.perf_counter()
        b = self.backend
        inputs = b._inputs(prepared['rendered'])
        width = inputs.input_ids.shape[1]
        timeout = self.config['cot_timeout_s']

        class Deadline(StoppingCriteria):
            expired = False
            def __call__(self, input_ids, scores, **kwargs):
                self.expired = time.perf_counter() - start >= timeout
                return self.expired

        deadline = Deadline()
        gen = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=budget,
            eos_token_id=sorted(b.terminal_ids), pad_token_id=b.tokenizer.pad_token_id,
            bos_token_id=b.tokenizer.bos_token_id, use_cache=True,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                output = b.model.generate(
                    **inputs, generation_config=gen, use_model_defaults=False,
                    stopping_criteria=StoppingCriteriaList([deadline]),
                    **greedy_overrides(budget),
                )
            torch.cuda.synchronize()
            decoded = decode_completion(
                b.tokenizer, output[0, width:].tolist(), b.terminal_ids, b.tokenizer.pad_token_id, budget
            )
            if deadline.expired and decoded['finish_reason'] != 'stop':
                decoded['finish_reason'] = 'timeout'
            result = decoded | {'status': 'OK'}
        except torch.cuda.OutOfMemoryError:
            result = {
                'text': '', 'finish_reason': 'oom', 'status': 'ERROR',
                'generated_tokens': None, 'generated_token_ids': None,
            }
            torch.cuda.empty_cache()
        result.update(
            input_tokens=width,
            latency_s=time.perf_counter() - start,
            call_latency_s=time.perf_counter() - call_started,
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        )
        return result

    def score_binary_yes_no(self, prepared):
        """Single forward pass: exact log P(NO) - log P(YES) over surface case variants."""
        import torch
        b = self.backend
        inputs = b._inputs(prepared['rendered'])
        width = inputs.input_ids.shape[1]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            logits = b.model(**inputs, use_cache=False).logits[0, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            lp_yes = torch.logsumexp(logp[self.yes_ids], dim=0).item()
            lp_no = torch.logsumexp(logp[self.no_ids], dim=0).item()
            top_id = int(torch.argmax(logits).item())
            top_str = b.tokenizer.decode([top_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        torch.cuda.synchronize()
        return {
            'input_tokens': width,
            'lp_yes': lp_yes,
            'lp_no': lp_no,
            'margin_no_minus_yes': lp_no - lp_yes,
            'p_no_normalized': float(torch.sigmoid(torch.tensor(lp_no - lp_yes)).item()),
            'top1_token_id': top_id,
            'top1_token_str': top_str,
            'latency_s': time.perf_counter() - start,
            'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'status': 'OK',
        }

    def score_final_letters(self, prepared):
        """Single forward pass at 'FINAL:' boundary: exact log P(' A'..' F') and F-vs-best-other margin."""
        import torch
        b = self.backend
        inputs = b._inputs(prepared['rendered'])
        width = inputs.input_ids.shape[1]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            logits = b.model(**inputs, use_cache=False).logits[0, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            letter_lp = {k: float(logp[tid].item()) for k, tid in self.letter_space_ids.items()}
            best_other = max(letter_lp[k] for k in 'ABCDE')
            margin_f = letter_lp['F'] - best_other
            probs = torch.softmax(torch.tensor([letter_lp[k] for k in 'ABCDEF']), dim=0)
            entropy = float((-(probs * torch.log(probs.clamp_min(1e-12))).sum()).item())
            top_letter = max('ABCDEF', key=lambda k: letter_lp[k])
        torch.cuda.synchronize()
        return {
            'input_tokens': width,
            'letter_logp': letter_lp,
            'margin_f_minus_best_other': margin_f,
            'p_f_among_abcdef': float(probs[5].item()),
            'entropy_abcdef': entropy,
            'top_letter': top_letter,
            'latency_s': time.perf_counter() - start,
            'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'status': 'OK',
        }

    def close(self):
        self.backend.close()
