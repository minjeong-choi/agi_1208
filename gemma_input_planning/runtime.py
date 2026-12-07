"""Resident, read-only local checkpoints; strict completion decoding and timing."""
import copy
import os
import time
from pathlib import Path

from gemma_abstention.backend import HFBackend,greedy_overrides
from gemma_abstention.contracts import require
from .core import decode_completion

class FrozenRuntime:
    def __init__(self,config):
        self.config=config
        # No weights are downloaded, copied, converted, or updated by this experiment.
        cache_root=os.environ.get('MODEL_CACHE_ROOT')
        for spec in config['models'].values():
            root=Path(spec['local_path']).resolve()
            require(root.exists(),'model snapshot path does not exist')
            if cache_root:
                allowed=Path(cache_root).resolve()
                require(root.is_relative_to(allowed),'model snapshot outside MODEL_CACHE_ROOT')
                for path in root.glob('*.safetensors'):
                    require(path.resolve().is_relative_to(allowed),'model blob outside MODEL_CACHE_ROOT')
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['CUDA_CACHE_DISABLE']='1'
        self.backends={};self.load_cost={}
        for role,old_role in [('M','M'),('S','R')]:
            started=time.perf_counter();b=HFBackend(copy.deepcopy(config));b.activate(old_role)
            self.backends[role]=b;self.load_cost[role]=time.perf_counter()-started
        import torch,transformers,tokenizers
        self.observed={role:b.observed[b.role] for role,b in self.backends.items()}
        self.environment={'torch':torch.__version__,'transformers':transformers.__version__,
                          'tokenizers':tokenizers.__version__,'cuda':torch.version.cuda,
                          'visible_device':os.environ.get('CUDA_VISIBLE_DEVICES'),
                          'gpu_name':torch.cuda.get_device_name(0),'load_seconds':self.load_cost,
                          'weights_updated':False,'model_downloads':False}

    def prepare(self,role,prompt,budget):
        b=self.backends[role];start=time.perf_counter();rendered=b.render(prompt);count=b.token_count(rendered)
        context=b.model.config.max_position_embeddings;cap=self.config['s_cap' if role=='S' else 'm_cap']
        return {'rendered':rendered,'input_tokens':count,'fits':count<=cap and count+budget<=context,
                'context_limit':context,'prepare_latency_s':time.perf_counter()-start}

    def generate(self,role,prepared,budget):
        import torch
        from transformers import GenerationConfig,StoppingCriteria,StoppingCriteriaList,LogitsProcessorList
        call_started=time.perf_counter()
        b=self.backends[role];inputs=b._inputs(prepared['rendered']);width=inputs.input_ids.shape[1]
        grammar=None;grammar_setup=0.
        if role=='S' and self.config['candidate']=='P2_STRUCTURED':
            from .structured import StructuredPlan
            setup=time.perf_counter()
            grammar=StructuredPlan(b.tokenizer,prepared['runtime_input'],width,b.terminal_ids)
            grammar_setup=time.perf_counter()-setup
        timeout=self.config['s_timeout_s' if role=='S' else 'm_timeout_s']
        class Deadline(StoppingCriteria):
            expired=False
            def __call__(self,input_ids,scores,**kwargs):
                self.expired=time.perf_counter()-start>=timeout
                return self.expired
        deadline=Deadline()
        gen=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=budget,
                             eos_token_id=sorted(b.terminal_ids),pad_token_id=b.tokenizer.pad_token_id,
                             bos_token_id=b.tokenizer.bos_token_id,use_cache=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:
            with torch.inference_mode():
                output=b.model.generate(**inputs,generation_config=gen,use_model_defaults=False,
                                        logits_processor=LogitsProcessorList([grammar] if grammar else []),
                                        stopping_criteria=StoppingCriteriaList([deadline]),**greedy_overrides(budget))
            torch.cuda.synchronize()
            decoded=decode_completion(b.tokenizer,output[0,width:].tolist(),b.terminal_ids,b.tokenizer.pad_token_id,budget)
            if deadline.expired and decoded['finish_reason']!='stop':decoded['finish_reason']='timeout'
            result=decoded|{'status':'OK'}
        except torch.cuda.OutOfMemoryError:
            result={'text':'','finish_reason':'oom','status':'ERROR','generated_tokens':None,'generated_token_ids':None,
                    'partial_output_tokens_unknown':True}
            torch.cuda.empty_cache()
        result.update(input_tokens=width,latency_s=time.perf_counter()-start,
                      grammar_setup_latency_s=grammar_setup,call_latency_s=time.perf_counter()-call_started,
                      peak_vram_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),prepare_latency_s=prepared.get('prepare_latency_s',0))
        return result

    def close(self):
        for b in self.backends.values():b.close()
