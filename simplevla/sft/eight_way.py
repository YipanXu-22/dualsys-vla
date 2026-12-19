"""Eight-way ZeRO with the original six-example, mean-per-example objective."""
import math
import torch
from accelerate.data_loader import SeedableRandomSampler
from torch.utils.data import Sampler

class Rows:
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, key):
        index, shard, parts, n = key
        return self.items[index], shard, parts, n

class EightSampler(Sampler):
    def __init__(self, data, seed):
        self.source = SeedableRandomSampler(data, data_seed=seed)
        self.count = len(data)
    def set_epoch(self, epoch): self.source.set_epoch(epoch)
    def __len__(self): return math.ceil(self.count / 6) * 8
    def __iter__(self):
        order = list(self.source)
        for offset in range(0, len(order), 6):
            group = order[offset:offset+6]
            n = len(group)
            for lane in range(8):
                i = lane % n
                yield group[i], lane // n, 1 + (7-i)//n, n

def split_targets(batch, shard, parts, n):
    labels = batch['labels']
    assert labels.size(0) == 1 and labels[0,0].item() == -100
    ids = (labels[0] != -100).nonzero().flatten()
    total = len(ids)
    if total < parts:
        raise ValueError('too few supervised tokens to split')
    lo, hi = total * shard // parts, total * (shard+1) // parts
    if parts > 1:
        labels[0, ids[:lo]] = -100
        labels[0, ids[hi:]] = -100
    # ZeRO averages eight rank gradients. Qwen uses a local mean over nonmasked targets.
    batch['rua_weight'] = 8.0 * (hi-lo) / (n * total)
    return batch

class Collate:
    def __init__(self, collate): self.collate = collate
    def __call__(self, rows):
        (row,shard,parts,n), = rows
        return split_targets(self.collate([row]),shard,parts,n)

def trainer_class(base):
    class EightTrainer(base):
        def _get_train_sampler(self, train_dataset=None):
            if self.args.world_size != 8 or self.args.gradient_accumulation_steps != 1:
                raise ValueError('expected 8 ranks x 1 microstep')
            if self.model_accepts_loss_kwargs or self.compute_loss_func is not None:
                raise ValueError('requires release Qwen local mean loss')
            return EightSampler(self.train_dataset,self.args.data_seed)
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
            weight = inputs.pop('rua_weight')
            result = super().compute_loss(model,inputs,return_outputs=return_outputs,
                                          num_items_in_batch=num_items_in_batch,**kwargs)
            return (result[0]*weight,result[1]) if return_outputs else result*weight
    return EightTrainer
