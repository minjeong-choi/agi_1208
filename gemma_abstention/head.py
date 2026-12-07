"""FP32 linear readout with domain/family-balanced source supervision."""
import copy
import math
from collections import Counter

import torch

from .backend import last_valid_pool, position_ids
from .contracts import require
from .evaluation import binary_diagnostics


class FrozenGuard(torch.nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__(); self.backbone = backbone.eval().requires_grad_(False)
        self.head = torch.nn.Linear(hidden_size, 1, bias=True, dtype=torch.float32)

    def train(self, mode=True):
        super().train(mode); self.backbone.eval(); return self

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids(attention_mask), use_cache=False,
                output_hidden_states=False, return_dict=True).last_hidden_state
            feature = last_valid_pool(hidden, attention_mask).float()
        return self.head(feature).squeeze(-1)


def validate_source_rows(rows, split):
    require(bool(rows), 'empty source split')
    require(len({r['sample_id'] for r in rows}) == len(rows), 'duplicate source IDs')
    for row in rows:
        require(row['partition'] == 'source' and row['split'] == split, 'source split firewall violation')
        require(row['gold'] in tuple('ABCDEF'), 'invalid source gold')


def family_weights(rows):
    counts = Counter((r['domain'],r['family_id']) for r in rows)
    families = Counter(d for d,_ in counts)
    return torch.tensor([1/(len(families)*families[r['domain']]*counts[(r['domain'],r['family_id'])])
                         for r in rows], dtype=torch.float32)


def train_head(train_x, train_rows, dev_x, dev_rows, output, feature_contract, source_manifest_hash,
               seed=17, epochs=3, learning_rate=1e-3, weight_decay=.01, batch_size=64):
    validate_source_rows(train_rows, 'guard_train'); validate_source_rows(dev_rows, 'model_dev')
    require(not ({r['family_id'] for r in train_rows} & {r['family_id'] for r in dev_rows}), 'train/dev family leakage')
    require(seed in (17,29,43) and 1 <= epochs <= 3 and batch_size > 0, 'unregistered train configuration')
    domains = sorted({r['domain'] for r in train_rows})
    require(set(domains) == {r['domain'] for r in dev_rows}, 'train/dev domains differ')
    for d in domains:
        require({r['gold'] == 'F' for r in dev_rows if r['domain'] == d} == {False, True}, 'dev domain lacks a class')
    x = torch.as_tensor(train_x, dtype=torch.float32).detach().cpu()
    dx = torch.as_tensor(dev_x, dtype=torch.float32).detach().cpu()
    require(x.ndim == dx.ndim == 2 and x.shape[1] == dx.shape[1], 'feature dimensions mismatch')
    require(len(x) == len(train_rows) and len(dx) == len(dev_rows), 'feature row mismatch')
    require(bool(torch.isfinite(x).all() and torch.isfinite(dx).all()), 'nonfinite training features')
    torch.manual_seed(seed); rng = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], 1, bias=True, dtype=torch.float32)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    weights = family_weights(train_rows); dw = family_weights(dev_rows)
    y = torch.tensor([float(r['gold'] == 'F') for r in train_rows]); dy = torch.tensor([float(r['gold'] == 'F') for r in dev_rows])
    history = []; best = None; best_state = None; best_epoch = None
    for epoch in range(1,epochs+1):
        head.train()
        # Uniform sampling with replacement; N*w_i makes each minibatch objective unbiased.
        for _ in range(math.ceil(len(x)/batch_size)):
            idx = torch.randint(len(x), (min(batch_size,len(x)),), generator=rng)
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(head(x[idx]).squeeze(-1),y[idx],reduction='none')
                    * weights[idx] * len(x)).mean()
            loss.backward()
            require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters()), 'nonfinite head gradient')
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.); optimizer.step()
        head.eval()
        with torch.no_grad():
            logits = head(dx).squeeze(-1); scores = logits.sigmoid().tolist()
            bce = float((torch.nn.functional.binary_cross_entropy_with_logits(logits,dy,reduction='none')*dw).sum())
        aucs = []
        for d in domains:
            inds = [i for i,r in enumerate(dev_rows) if r['domain'] == d]
            aucs.append(binary_diagnostics([int(dy[i]) for i in inds],[scores[i] for i in inds])['auroc'])
        macro = sum(aucs)/len(aucs); history.append({'epoch':epoch,'domain_macro_auroc':macro,'weighted_bce':bce})
        key = (macro, -bce, -epoch)
        if best is None or key > best:
            best = key; best_state = copy.deepcopy(head.state_dict()); best_epoch = epoch
    metadata = {'hidden_size':x.shape[1], 'feature_contract':feature_contract, 'source_manifest_hash':source_manifest_hash,
        'seed':seed, 'selected_epoch':best_epoch, 'dev_history':history,
        'train_config':{'epochs':epochs,'learning_rate':learning_rate,'weight_decay':weight_decay,'batch_size':batch_size,
                        'optimizer':'AdamW','gradient_clip':1.,'sampling':'uniform replacement, N*row_weight'},
        'backbone_updates':False, 'dtype':'float32'}
    payload = dict(metadata, state_dict=best_state)
    torch.save(payload, output)
    loaded, _ = load_head(output, feature_contract)
    head.load_state_dict(best_state)
    with torch.no_grad(): torch.testing.assert_close(head(dx), loaded(dx), rtol=0, atol=0)
    return metadata


def load_head(path, expected_contract):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    require(payload['feature_contract'] == expected_contract, 'head/template/feature version mismatch')
    head = torch.nn.Linear(payload['hidden_size'],1,bias=True,dtype=torch.float32)
    head.load_state_dict(payload['state_dict'], strict=True); head.eval().requires_grad_(False)
    return head, {k:v for k,v in payload.items() if k != 'state_dict'}


def score_function(head):
    def score(feature):
        with torch.no_grad(): return float(head(torch.tensor(feature,dtype=torch.float32)).sigmoid().item())
    return score
