"""ImageNet-1k loaders of the ΔPC and TanPC runs, with the DeiT augmentations.

Training: random resized crop (bicubic), horizontal flip and RandAugment(2, 9) on the CPU workers; normalisation,
mixup (0.8) or cutmix (1.0), and label smoothing (0.1) on the GPU, from the parameters drawn by sample_mix_params.
Evaluation: resize to img * 256 / 224 (bicubic) and centre crop. Batches are uint8 (B, 3, img, img).
The data is read from the ImageNet folder (train/, val/) or from its packed copy (see pack_imagenet.py).
"""
import io
import os
import pickle
import queue
import threading
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


CORRUPT_RELPATH = os.path.join("train", "n02100877", "n02100877_6036.JPEG")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _one_thread(_worker_id):
    """One thread per DataLoader worker, so that many workers do not oversubscribe the CPU cores."""
    torch.set_num_threads(1)


def transforms(img: int, train: bool, randaug_n: int = 2, randaug_m: int = 9):
    if train:
        ops = [
            T.RandomResizedCrop(img, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
        ]
        if randaug_n > 0:
            ops.append(T.RandAugment(num_ops=randaug_n, magnitude=randaug_m))
    else:
        ops = [
            T.Resize(int(round(img * 256 / 224)), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(img),
        ]
    return T.Compose(ops + [T.PILToTensor()])


def list_split(root: str, split: str):
    """Sorted class folders of root/split and the (path, label) of every image, without the one corrupt JPEG."""
    split_dir = os.path.join(root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"ImageNet split directory not found: {split_dir}")
    classes = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d)))
    corrupt_abs = os.path.abspath(os.path.join(root, CORRUPT_RELPATH))
    samples = []
    for idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            img_path = os.path.join(cls_dir, fname)
            if os.path.abspath(img_path) == corrupt_abs:
                continue
            samples.append((img_path, idx))
    return classes, samples


class ImageNet1kDataset(Dataset):
    """ImageNet-1k from its folder. The file list can be cached in index_cache, to skip the listing on restarts."""

    def __init__(self, root: str, split: str = "train", transform=None, index_cache: str = ""):
        self.transform = transform
        split_dir = os.path.abspath(os.path.join(root, split))

        cached = None
        if index_cache and os.path.exists(index_cache):
            try:
                with open(index_cache, "rb") as f:
                    obj = pickle.load(f)
                if obj.get("root") == split_dir:
                    cached = obj
            except Exception:
                cached = None

        if cached is not None:
            self.classes = cached["classes"]
            self.samples = cached["samples"]
        else:
            self.classes, self.samples = list_split(root, split)
            if index_cache:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(index_cache)), exist_ok=True)
                    tmp = f"{index_cache}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump({"root": split_dir, "classes": self.classes, "samples": self.samples}, f)
                    os.replace(tmp, index_cache)
                except OSError:
                    pass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, target = self.samples[index]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


class BlobImageNet1kDataset(Dataset):
    """ImageNet-1k from its packed copy: one file of JPEG bytes per split and a table of offsets and labels."""

    def __init__(self, root: str, split: str = "train", transform=None):
        self.bin_path = os.path.join(root, f"{split}.bin")
        meta = np.load(os.path.join(root, f"{split}_meta.npz"), allow_pickle=False)
        self.classes = [str(c) for c in meta["classes"].tolist()]
        self.offsets = meta["offsets"]
        self.lengths = meta["lengths"]
        self.labels = meta["labels"]
        self.transform = transform
        self._fd = None

    def __len__(self):
        return len(self.labels)

    def read(self, index) -> bytes:
        if self._fd is None:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
        return os.pread(self._fd, int(self.lengths[index]), int(self.offsets[index]))

    def __getitem__(self, index):
        with Image.open(io.BytesIO(self.read(index))) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_fd"] = None
        return d


def is_packed(data_dir: str) -> bool:
    return (os.path.exists(os.path.join(data_dir, "train.bin"))
            and os.path.exists(os.path.join(data_dir, "train_meta.npz")))


def make_loader(dataset, batch_size: int, shuffle: bool, workers: int, prefetch_factor: int = 4, seed: int = 0):
    gen = torch.Generator()
    gen.manual_seed(seed)
    kw = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=False,
        drop_last=True,
        generator=gen if shuffle else None,
    )
    if workers > 0:
        kw["worker_init_fn"] = _one_thread
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kw)


def loaders(img: int, batch_size: int, eval_batch_size: int, *, data_dir: str,
            workers: int = 32, randaug_n: int = 2, randaug_m: int = 9, seed: int = 0,
            prefetch_factor: int = 4, index_cache_dir: str = ""):
    """(train_loader, val_loader, n_train, n_val) for the ImageNet folder or its packed copy at data_dir."""
    torch.manual_seed(seed)
    tf_train = transforms(img, True, randaug_n, randaug_m)
    tf_val = transforms(img, False)
    if is_packed(data_dir):
        tr = BlobImageNet1kDataset(data_dir, "train", tf_train)
        va = BlobImageNet1kDataset(data_dir, "val", tf_val)
    else:
        cache = lambda split: os.path.join(index_cache_dir, f"in1000_{split}.idx.pkl") if index_cache_dir else ""
        tr = ImageNet1kDataset(data_dir, "train", tf_train, index_cache=cache("train"))
        va = ImageNet1kDataset(data_dir, "val", tf_val, index_cache=cache("val"))
    assert tr.classes == va.classes, "train / val class folders differ"
    train = make_loader(tr, batch_size, shuffle=True, workers=workers, prefetch_factor=prefetch_factor, seed=seed)
    val = make_loader(va, eval_batch_size, shuffle=False, workers=max(1, workers // 2), prefetch_factor=2, seed=seed)
    return train, val, len(tr), len(va)


def sample_mix_params(H: int, W: int, rng: np.random.Generator,
                      mixup: float = 0.8, cutmix: float = 1.0, switch: float = 0.5):
    """Mixup or cutmix parameters of one batch (timm rule): (use_cut, lam, y0, y1, x0, x1)."""
    if mixup <= 0 and cutmix <= 0:
        return (False, np.float32(1.0), np.int32(0), np.int32(0), np.int32(0), np.int32(0))
    use_cut = cutmix > 0 and (mixup <= 0 or rng.random() < switch)
    if use_cut:
        lam = float(rng.beta(cutmix, cutmix))
        rh, rw = int(H * np.sqrt(1.0 - lam)), int(W * np.sqrt(1.0 - lam))
        cy, cx = int(rng.integers(H)), int(rng.integers(W))
        y0, y1 = int(np.clip(cy - rh // 2, 0, H)), int(np.clip(cy + rh // 2, 0, H))
        x0, x1 = int(np.clip(cx - rw // 2, 0, W)), int(np.clip(cx + rw // 2, 0, W))
        lam = 1.0 - (y1 - y0) * (x1 - x0) / float(H * W)
        return (True, np.float32(lam), np.int32(y0), np.int32(y1), np.int32(x0), np.int32(x1))
    lam = float(rng.beta(mixup, mixup))
    return (False, np.float32(lam), np.int32(0), np.int32(0), np.int32(0), np.int32(0))


class AsyncRawPrefetcher:
    """Reads the batches of one epoch in a background thread and draws their mix parameters.

    Yields (x uint8 (B, 3, H, W), y int32 (B,), mix parameters).
    """

    def __init__(self, loader, img: int, rng: np.random.Generator,
                 mixup: float = 0.8, cutmix: float = 1.0, switch: float = 0.5, maxsize: int = 4):
        self.loader = loader
        self.img = img
        self.rng = rng
        self.mixup = mixup
        self.cutmix = cutmix
        self.switch = switch
        self.maxsize = maxsize
        self._stop = threading.Event()
        self._q = None
        self._thread = None

    def __iter__(self):
        self._stop.clear()
        self._q = queue.Queue(maxsize=self.maxsize)
        sentinel = object()

        def _producer():
            try:
                for xb, yb in self.loader:
                    if self._stop.is_set():
                        break
                    x_np = xb.numpy() if isinstance(xb, torch.Tensor) else xb
                    y_np = yb.numpy().astype(np.int32) if isinstance(yb, torch.Tensor) else yb.astype(np.int32)
                    mp = sample_mix_params(self.img, self.img, self.rng, self.mixup, self.cutmix, self.switch)
                    while not self._stop.is_set():
                        try:
                            self._q.put((x_np, y_np, mp), timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as err:
                self._q.put(err)
            finally:
                self._q.put(sentinel)

        self._thread = threading.Thread(target=_producer, daemon=True)
        self._thread.start()
        try:
            while True:
                item = self._q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.close()

    def close(self):
        self._stop.set()
        if self._q is not None:
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
