"""Regenerate GenImage CLIP caches used by train_clip_seeds.py."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm


class CLIPImageDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row['path']) as image:
            x = self.transform(image.convert('RGB'))
        return x, int(row['label'])


def atomic_save(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_valid(path, frame):
    if not path.exists():
        return None
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload['features'].shape == (len(frame), 512)
                and payload['features'].dtype == torch.float32
                and torch.isfinite(payload['features']).all().item()
                and torch.equal(payload['labels'], torch.tensor(frame['label'].to_numpy(), dtype=torch.long))
                and payload['hashes'] == frame['hash'].tolist()):
            return payload
    except Exception as exc:
        print(f'Invalid cache {path}: {exc}')
    return None


def extract(args):
    import open_clip
    df = pd.read_csv(args.manifest)
    columns = ['relative_path', 'hash', 'label', 'split', 'generator']
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'Missing manifest columns: {sorted(missing)}')
    if args.data_root:
        df['path'] = df['relative_path'].map(lambda p: str(Path(args.data_root).resolve() / p))
    if 'path' not in df:
        raise ValueError('Provide --data-root or a manifest with valid path values.')
    if not df['label'].isin([0, 1]).all() or not df['split'].isin(['train', 'val', 'test']).all():
        raise ValueError('Invalid labels or splits.')
    if not df.loc[df['split'].isin(['train', 'val']), 'generator'].eq('sd14').all():
        raise ValueError('Training and validation must contain only sd14.')
    identity = df[columns].to_csv(index=False).encode()
    manifest_id = hashlib.sha256(identity + b'ViT-B-16|openai|eval|normalized|fp16-v1').hexdigest()[:16]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise RuntimeError('Original extraction uses CUDA FP16. Use --allow-cpu for FP32 extraction into a separate output directory.')
    cache = Path(args.output) / 'clip_cache'
    cache.mkdir(parents=True, exist_ok=True)
    precision = 'cuda-fp16' if device.type == 'cuda' else 'cpu-fp32'
    marker = cache / f'{manifest_id}_precision.txt'
    if marker.exists() and marker.read_text().strip() != precision:
        raise RuntimeError('Cache precision mismatch. Use a separate output directory.')
    if device.type == 'cpu' and not marker.exists() and list(cache.glob(f'{manifest_id}_*')):
        raise RuntimeError('Existing cache has unknown precision. Use a separate output directory.')
    marker.write_text(precision)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'Device: {device}; manifest ID: {manifest_id}; precision: {precision}')
    encoder = preprocess = None
    for split in ['train', 'val', 'test']:
        frame = df[df['split'] == split].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f'Empty split: {split}')
        destination = cache / f'{manifest_id}_{split}.pt'
        if load_valid(destination, frame) is not None:
            print(f'Valid cache exists: {destination}')
            continue
        if encoder is None:
            encoder, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
            encoder = encoder.to(device).eval().requires_grad_(False)
        block_dir = cache / f'{manifest_id}_{split}_blocks'
        block_dir.mkdir(exist_ok=True)
        blocks = []
        for start in tqdm(range(0, len(frame), args.block_size), desc=f'{split} blocks'):
            block = frame.iloc[start:start + args.block_size].reset_index(drop=True)
            path = block_dir / f'{start:08d}.pt'
            payload = load_valid(path, block)
            if payload is None:
                loader = DataLoader(CLIPImageDataset(block, preprocess), batch_size=args.batch,
                                    shuffle=False, num_workers=args.workers, pin_memory=device.type == 'cuda')
                features, labels = [], []
                with torch.inference_mode():
                    for images, targets in tqdm(loader, desc='Encoding', leave=False):
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                            embeddings = encoder.encode_image(images.to(device, non_blocking=True))
                        features.append(F.normalize(embeddings.float(), dim=-1).cpu())
                        labels.append(targets.long())
                payload = {'features': torch.cat(features), 'labels': torch.cat(labels), 'hashes': block['hash'].tolist()}
                if not torch.isfinite(payload['features']).all():
                    raise RuntimeError('Non-finite embeddings')
                atomic_save(payload, path)
            blocks.append(payload)
        atomic_save({'features': torch.cat([b['features'] for b in blocks]),
                     'labels': torch.cat([b['labels'] for b in blocks]),
                     'hashes': frame['hash'].tolist()}, destination)
        if load_valid(destination, frame) is None:
            raise RuntimeError(f'Cache validation failed: {destination}')
        for path in block_dir.glob('*.pt'):
            path.unlink()
        print(f'Saved {destination}: {len(frame)} x 512')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-root', help='Root containing the manifest relative_path entries')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--block-size', type=int, default=3200)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if args.batch < 1 or args.block_size < 1 or args.workers < 0:
        parser.error('Batch and block size must be positive; workers must be nonnegative.')
    extract(args)
