"""ImageNet-1k loader of the backpropagation twin: the augmentations of ../dpc/vit_data.py on uint8 tensors.

The JPEGs are decoded by torchvision.io.decode_jpeg (PIL for the few files it cannot read) and transformed with
torchvision.transforms.v2; the horizontal flip is applied on the GPU by train_vit_bp.py. Reads the packed copy of
ImageNet only (see ../dpc/pack_imagenet.py).
"""
import io
from PIL import Image
import torch
import torchvision.io as tvio
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F2

from vit_data import MEAN, STD, AsyncRawPrefetcher, BlobImageNet1kDataset, is_packed, make_loader  # noqa: F401


def fast_transforms(img: int, train: bool, randaug_n: int = 2, randaug_m: int = 9):
    """uint8 (3, H, W) -> uint8 (3, img, img); training: random resized crop and RandAugment (flip on the GPU)."""
    if train:
        ops = [v2.RandomResizedCrop(img, interpolation=v2.InterpolationMode.BICUBIC, antialias=True)]
        if randaug_n > 0:
            ops.append(v2.RandAugment(num_ops=randaug_n, magnitude=randaug_m))
    else:
        ops = [
            v2.Resize(int(round(img * 256 / 224)), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
            v2.CenterCrop(img),
        ]
    return v2.Compose(ops)


class FastBlobImageNet1kDataset(BlobImageNet1kDataset):
    """Packed ImageNet-1k decoded to uint8 tensors."""

    def __getitem__(self, index):
        raw = self.read(index)
        try:
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            img = tvio.decode_jpeg(buf, mode=tvio.ImageReadMode.RGB)
        except Exception:
            with Image.open(io.BytesIO(raw)) as im:
                img = F2.pil_to_tensor(im.convert("RGB"))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])


def loaders(img: int, batch_size: int, eval_batch_size: int, *, data_dir: str,
            workers: int = 48, randaug_n: int = 2, randaug_m: int = 9, seed: int = 0, prefetch_factor: int = 4):
    """(train_loader, val_loader, n_train, n_val) for the packed ImageNet at data_dir."""
    torch.manual_seed(seed)
    if not is_packed(data_dir):
        raise FileNotFoundError(f"no packed ImageNet at {data_dir} (see ../dpc/pack_imagenet.py)")
    tr = FastBlobImageNet1kDataset(data_dir, "train", fast_transforms(img, True, randaug_n, randaug_m))
    va = FastBlobImageNet1kDataset(data_dir, "val", fast_transforms(img, False))
    assert tr.classes == va.classes, "train / val class folders differ"
    train = make_loader(tr, batch_size, shuffle=True, workers=workers, prefetch_factor=prefetch_factor, seed=seed)
    val = make_loader(va, eval_batch_size, shuffle=False, workers=min(8, max(4, workers // 6)),
                      prefetch_factor=2, seed=seed)
    return train, val, len(tr), len(va)
