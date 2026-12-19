"""Prepare a separate A800 round-two configuration without launching training."""
import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = '781e6e06da69da087088426b42ff68079bde8f6e420f324ce63dd1492031b1eb'
SCHEDULE = '1840d4598afd6e6875b11759e398f7b183330b338a346f6b2507545e3b475fe7'


def prepare(base, model):
    cfg = json.loads(base.read_text(encoding='utf-8'))
    bank = Path(cfg['storage']) / 'data/rl_libero_pro_721'
    manifest = bank / 'manifest.tsv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError('RL721 manifest differs from the frozen release')
    schedule = json.loads((bank / 'acceptance/schedule.json').read_text())['schedule']
    if hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest() != SCHEDULE:
        raise ValueError('Unexpected 30-step schedule')
    if not (bank / 'contract.json').is_file() or not (bank / 'states').is_dir():
        raise ValueError('Missing RL721 initial states')
    if not (bank / 'packages/liberopro/liberopro/assets').is_dir():
        raise ValueError('Bind the simulator dependencies with verify_tasks.py --bind')
    if not (model / 'config.json').is_file() or not list(model.glob('*.safetensors')):
        raise ValueError('Expected the first round step 30 actor/huggingface directory')
    if sorted(Path(x['path']).name for x in cfg['evaluation_manifests']) != [
            'libero160.tsv', 'libero_pro800.tsv']:
        raise ValueError('Expected both original evaluation manifests')
    for entry in cfg['evaluation_manifests']:
        if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Evaluation manifest checksum mismatch')
    cfg.update(model=str(model.resolve()), manifest=str(manifest), training_bank=str(bank),
               dataset='rl_libero_pro_721', dedicated_tools=False, pro_every_eval=True)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Generated A800 rl.json')
    parser.add_argument('--model', type=Path, required=True, help='Round-one HF export')
    args = parser.parse_args()
    output = args.base.with_name('rl721.json')
    config = prepare(args.base, args.model)
    content = json.dumps(config, ensure_ascii=False, indent=2) + '\n'
    if output.exists():
        if output.read_text(encoding='utf-8') != content:
            raise FileExistsError(f'Different settings already exist in {output}')
    else:
        with output.open('x', encoding='utf-8') as stream:
            stream.write(content)
    print(output)


if __name__ == '__main__':
    main()
