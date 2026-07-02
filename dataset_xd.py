import os
import numpy as np
import torch
import torch.utils.data as data

from utils import process_feat


def load_5crop_feature(path, num_crops=5):
    """Load crop-0 anchor path and average the matching crop features."""
    path = path.strip()
    crop_paths = []
    for crop_idx in range(num_crops):
        if "__0.npy" in path:
            crop_path = path.replace("__0.npy", f"__{crop_idx}.npy")
        elif "_0.npy" in path:
            crop_path = path.replace("_0.npy", f"_{crop_idx}.npy")
        else:
            raise ValueError(f"Expected a crop-0 anchor path, got: {path}")
        crop_paths.append(crop_path)

    crops = []
    for crop_path in crop_paths:
        if not os.path.exists(crop_path):
            raise FileNotFoundError(f"Missing 5-crop feature: {crop_path}")
        crops.append(np.load(crop_path).astype(np.float32))

    min_len = min(crop.shape[0] for crop in crops)
    crops = [crop[:min_len] for crop in crops]
    return np.mean(np.stack(crops, axis=0), axis=0).astype(np.float32)


def load_feature(path, crop_mode="5crop"):
    """Load a feature file with explicit crop handling."""
    path = path.strip()
    if crop_mode == "5crop" and ("__0.npy" in path or "_0.npy" in path):
        return load_5crop_feature(path)

    features = np.load(path).astype(np.float32)
    if features.ndim == 3:
        features = features.mean(axis=1).astype(np.float32)
    return features


class Dataset(data.Dataset):
    """
    Feature-list Dataset for DeepMIL.

    Training:
        XD label_A / UCF Normal videos -> normal
        others                         -> abnormal

    Testing:
        use the whole test list without splitting.
    """

    def __init__(self, args, is_normal=True, transform=None, test_mode=False):
        self.modality = args.modality
        self.is_normal = is_normal
        self.transform = transform
        self.test_mode = test_mode
        self.crop_mode = getattr(args, "crop_mode", "5crop")

        if test_mode:
            self.rgb_list_file = args.test_rgb_list
        else:
            self.rgb_list_file = args.rgb_list

        self._parse_list()

    @staticmethod
    def _is_normal_path(path):
        name = os.path.basename(path).lower()
        return "label_a" in name or "normal" in name

    def _parse_list(self):
        with open(self.rgb_list_file, "r") as f:
            self.list = [line.strip() for line in f if line.strip()]

        # Test set: keep all videos in the test list.
        if self.test_mode:
            return

        # Train set: split normal / abnormal by filename convention.
        # XD-Violence uses label_A for normal videos; UCF-Crime uses Normal_*.
        if self.is_normal:
            self.list = [p for p in self.list if self._is_normal_path(p)]
        else:
            self.list = [p for p in self.list if not self._is_normal_path(p)]

        if len(self.list) == 0:
            raise RuntimeError(
                f"Empty dataset split. is_normal={self.is_normal}, "
                f"list_file={self.rgb_list_file}"
            )

    def __getitem__(self, index):
        path = self.list[index]
        features = load_feature(path, self.crop_mode)

        # Training: sample/resize each video feature sequence to 32 snippets.
        # Testing: keep original temporal length for frame-level evaluation.
        if not self.test_mode:
            features = process_feat(features, 32).astype(np.float32)

        return torch.from_numpy(features)

    def __len__(self):
        return len(self.list)
