"""Frozen text-only Gemma, at most four visible GPUs; sequential single-device loads."""
import gc
import hashlib
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import FEATURE_VERSION, content_hash, require, text_hash


class InferenceFailure(RuntimeError):
    """Recoverable per-item execution failure. Configuration errors must propagate."""

    def __init__(self,message,cost=None):
        super().__init__(message); self.cost=cost


@dataclass
class Completion:
    text: str
    finish_reason: str
    prefill_tokens: int
    generated_tokens: int
    latency_s: float
    peak_vram_bytes: int
    batch_size: int = 1
    batch_wall_time_s: float = None

    def as_dict(self): return asdict(self)


def select_gpu(value, apply=True):
    devices = value.split(',') if isinstance(value, str) else []
    require(1 <= len(devices) <= 4 and len(set(devices)) == len(devices)
            and all(re.fullmatch(r'\d+|GPU-[a-fA-F0-9-]+', x) is not None for x in devices),
            'one to four distinct GPU indices/UUIDs are allowed (maximum four)')
    require(int(os.environ.get('WORLD_SIZE', '1')) == 1 and int(os.environ.get('LOCAL_WORLD_SIZE', '1')) == 1,
            'distributed execution is forbidden')
    if apply:
        require('torch' not in sys.modules, 'select GPU before importing torch')
        os.environ['CUDA_VISIBLE_DEVICES'] = value
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    return value


def terminal_completion(new_tokens, terminal_ids, budget):
    require(bool(terminal_ids) and budget > 0, 'terminal IDs/budget must be locked')
    for i, token in enumerate(new_tokens):
        if token in terminal_ids: return new_tokens[:i+1], 'stop'
    return list(new_tokens), 'length' if len(new_tokens) >= budget else 'incomplete'


def greedy_overrides(budget):
    # Transformers 4.52 fills GenerationConfig default-valued fields from model defaults.
    # Explicit generate kwargs are applied AFTER that merge, so do_sample cannot revert to True.
    return {'do_sample':False,'num_beams':1,'max_new_tokens':budget,'min_new_tokens':0,
            'temperature':1.,'top_p':1.,'top_k':50,'repetition_penalty':1.,'use_cache':True,'disable_compile':True}


def position_ids(mask):
    return (mask.long().cumsum(-1)-1).masked_fill(mask == 0, 0)


def last_valid_pool(hidden, mask):
    import torch
    require(mask.ndim == 2 and hidden.shape[:2] == mask.shape, 'hidden/mask shape mismatch')
    require(bool((mask.sum(-1) > 0).all()), 'all-padding input')
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(-1).values
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def tensor_checksum(module):
    """Selected tensor checksum: deterministic first/middle/last 64 values per parameter."""
    import torch
    h = hashlib.sha256()
    for name, tensor in module.named_parameters():
        h.update(name.encode()); h.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        flat = tensor.detach().reshape(-1)
        for start in [0, max(0, flat.numel()//2-32), max(0, flat.numel()-64)]:
            h.update(flat[start:start+64].cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verified_local_snapshot(spec):
    """Local revision arguments are ignored by HF; verify snapshot layout AND blob bytes."""
    path = Path(spec['local_path']).resolve()
    require(path.name == spec['revision'] == spec['tokenizer_revision'] and path.parent.name == 'snapshots'
            and path.parent.parent.name == 'models--'+spec['id'].replace('/','--'),
            'local checkpoint is not the requested repository/revision snapshot')
    from .storage import file_hash
    files = [p for p in path.iterdir() if p.is_file()]
    require(any(p.name.endswith('.safetensors') for p in files), 'local checkpoint weights missing')
    hashes = {}
    for file in files:
        target = file.resolve(); blob = target.name
        require(file.is_symlink() and target.parent == path.parent.parent/'blobs'
                and re.fullmatch('[a-f0-9]{40}|[a-f0-9]{64}',blob) is not None, 'unverified local snapshot blob')
        sha256 = file_hash(file)
        if len(blob) == 64:
            require(sha256 == blob, 'local LFS blob corrupted')
        else:
            data = file.read_bytes()
            require(hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() == blob, 'local git blob corrupted')
        hashes[file.name] = sha256
    return hashes


def resolve_snapshot(spec, config, download=None):
    """Resolve outer checkpoint before Gemma3TextConfig drops the outer commit metadata."""
    require(spec['revision']==spec['tokenizer_revision'], 'primary uses the tokenizer from the same checkpoint revision')
    if spec.get('local_path'):
        location=spec['local_path']
    else:
        if download is None:
            from huggingface_hub import snapshot_download
            download=snapshot_download
        location=download(repo_id=spec['id'],revision=spec['revision'],cache_dir=config['cache_dir'],
                          local_files_only=config.get('local_files_only',True),
                          allow_patterns=['*.json','*.safetensors','*.model','*.jinja'])
    hashes=verified_local_snapshot(dict(spec,local_path=location))
    return str(Path(location).resolve()),hashes


class HFBackend:
    def __init__(self, config):
        self.config = config
        self.auditor_batch_size = config.get('auditor_batch_size',1)
        require(type(self.auditor_batch_size) is int and 1 <= self.auditor_batch_size <= 8, 'R batch size must be 1..8')
        self.contract = {'models': config['models'], 'dtype': config['dtype'],
                         'attention_backend': config['attention_backend'], 'seed': 17,
                         'feature_version': FEATURE_VERSION, 'add_generation_prompt': True,
                         'generation_disable_compile':True,
                         'auditor_batch_size':self.auditor_batch_size,
                         'loader': 'Gemma3ForCausalLM', 'experiment_kind': 'primary'}
        self.model = None; self.tokenizer = None; self.role = None; self.observed = {}

    def activate(self, role):
        role = 'M' if role == 'G' else role
        if role == self.role: return
        self.close()
        import torch
        from transformers import AutoTokenizer, Gemma3ForCausalLM
        require(torch.cuda.is_available() and 1 <= torch.cuda.device_count() <= 4,
                'production model execution requires one to four visible CUDA devices')
        spec = self.config['models'][role]
        for key in ['revision','tokenizer_revision']:
            require(isinstance(spec.get(key), str) and re.fullmatch('[a-f0-9]{40}', spec[key]) is not None,
                    'unresolved model/tokenizer revision')
        require(self.config['dtype'] in ('bfloat16','float32'), 'unsupported dtype; use a distinct registered experiment')
        if self.config['dtype'] == 'bfloat16': require(torch.cuda.is_bf16_supported(), 'BF16 unavailable')
        torch.manual_seed(17); torch.cuda.manual_seed_all(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        kwargs = {'cache_dir': self.config['cache_dir'], 'local_files_only': self.config.get('local_files_only', True)}
        location, local_hashes = resolve_snapshot(spec,self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(location, revision=spec['tokenizer_revision'], **kwargs)
        self.tokenizer.padding_side = 'left'
        self.model, info = Gemma3ForCausalLM.from_pretrained(
            location, revision=spec['revision'], torch_dtype=getattr(torch, self.config['dtype']),
            attn_implementation=self.config['attention_backend'], output_loading_info=True, **kwargs)
        for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            if key in info: info[key]=sorted(info[key],key=str)
        require(not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'),
                'checkpoint has missing/mismatched text parameters: ' + str(info))
        unexpected = info.get('unexpected_keys', [])
        require(all('vision' in k or 'multi_modal_projector' in k for k in unexpected), 'unexpected text checkpoint keys')
        require(not hasattr(self.model, 'vision_tower'), 'text-only loader unexpectedly loaded vision tower')
        self.model.eval().requires_grad_(False).to('cuda:0'); self.role = role
        ids = self.model.generation_config.eos_token_id
        self.terminal_ids = set(ids if isinstance(ids, list) else [ids])
        require(None not in self.terminal_ids and bool(self.terminal_ids), 'missing terminal token IDs')
        observed = {'model_revision': spec['revision'], 'tokenizer_revision': spec['tokenizer_revision'],
                    'template_hash': text_hash(self.tokenizer.get_chat_template()),
                    'tokenizer_hash': text_hash(self.tokenizer.backend_tokenizer.to_str()),
                    'terminal_ids': sorted(self.terminal_ids), 'loader_class': type(self.model).__name__,
                    'hidden_size': self.model.config.hidden_size, 'feature_version': FEATURE_VERSION,
                    'dtype': self.config['dtype'], 'attention_backend': self.config['attention_backend'],
                    'generation_disable_compile':True,
                    'selected_tensor_checksum': tensor_checksum(self.model), 'loading_info': info,
                    'vision_tower_loaded': False, 'add_generation_prompt': True, 'local_file_hashes':local_hashes}
        if spec.get('observed') is not None:
            require(observed == spec['observed'], 'model/tokenizer/template/feature lock mismatch')
        self.observed[role] = observed

    def render(self, prompt):
        require(self.tokenizer is not None, 'activate model before rendering')
        return self.tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
                                                  add_generation_prompt=True)

    def token_count(self, rendered):
        return len(self.tokenizer(rendered, add_special_tokens=False, truncation=False)['input_ids'])

    def _inputs(self, rendered):
        return self.tokenizer(rendered, add_special_tokens=False, return_tensors='pt',
                              padding=True, truncation=False).to('cuda:0')

    def generate(self, rendered, max_new_tokens):
        return self.generate_batch([rendered],max_new_tokens)[0]

    def generate_batch(self, rendered, max_new_tokens):
        import torch
        from transformers import GenerationConfig
        require(isinstance(rendered,list) and 1 <= len(rendered) <= 8, 'generation batch size must be 1..8')
        require(len(rendered)==1 or self.role=='R','only R uses batched generation')
        inputs = self._inputs(rendered); width = inputs.input_ids.shape[1]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
        # Explicit greedy config avoids inherited sampling and hidden minimum-token constraints.
        generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
            eos_token_id=sorted(self.terminal_ids), pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id, use_cache=True)
        try:
            with torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=generation,use_model_defaults=False,**greedy_overrides(max_new_tokens))
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as exc:
            cost={'prefill_tokens':int(inputs.attention_mask.sum()),'generated_tokens':None,
                  'latency_s':time.perf_counter()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(),
                  'partial_output_tokens_unknown':True}
            torch.cuda.empty_cache(); raise InferenceFailure('OOM',cost=cost) from exc
        elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();completions=[]
        for row,tokens in enumerate(output[:,width:].tolist()):
            new,finish=terminal_completion(tokens,self.terminal_ids,max_new_tokens)
            completions.append(Completion(self.tokenizer.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                finish,int(inputs.attention_mask[row].sum()),len(new),elapsed,peak,len(rendered),elapsed))
        return completions

    def feature(self, rendered):
        import torch
        require(self.role == 'M', 'G must use the M checkpoint')
        inputs = self._inputs(rendered)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
        try:
            with torch.no_grad():
                hidden = self.model.model(**inputs, position_ids=position_ids(inputs.attention_mask),
                    use_cache=False, output_hidden_states=False, return_dict=True).last_hidden_state
                h = last_valid_pool(hidden, inputs.attention_mask).float().cpu()[0]
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as exc:
            cost={'prefill_tokens':int(inputs.attention_mask.sum()),'latency_s':time.perf_counter()-start,
                  'peak_vram_bytes':torch.cuda.max_memory_allocated()}
            torch.cuda.empty_cache(); raise InferenceFailure('OOM',cost=cost) from exc
        if not bool(torch.isfinite(h).all()): raise InferenceFailure('G_NONFINITE_FEATURE')
        return h.tolist(), {'latency_s': time.perf_counter()-start, 'prefill_tokens': int(inputs.attention_mask.sum()),
                           'peak_vram_bytes': torch.cuda.max_memory_allocated()}

    def close(self):
        if self.model is not None and self.role in self.observed:
            require(all(not p.requires_grad and p.grad is None for p in self.model.parameters()), 'backbone gradient detected')
            require(tensor_checksum(self.model) == self.observed[self.role]['selected_tensor_checksum'], 'backbone changed')
        self.model = None; self.tokenizer = None; self.role = None; gc.collect()
        if 'torch' in sys.modules:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
