import os
from pathlib import Path
import numpy as np


NUM_CROPS = 5
SRC_LISTS = {
    "train": "list/train_0.list",
    "test": "list/test_0.list",
}
OUT_ROOT = Path("dataset_5crop_avg")
OUT_LIST_DIR = Path("list")


def crop_paths(anchor):
    anchor = anchor.strip()
    paths = []
    for i in range(NUM_CROPS):
        if "__0.npy" in anchor:
            p = anchor.replace("__0.npy", f"__{i}.npy")
        elif "_0.npy" in anchor:
            p = anchor.replace("_0.npy", f"_{i}.npy")
        else:
            raise ValueError(f"Not a crop-0 anchor path: {anchor}")
        paths.append(p)
    return paths


def average_5crop(anchor):
    crops = []
    for p in crop_paths(anchor):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        crops.append(np.load(p).astype(np.float32))

    min_len = min(x.shape[0] for x in crops)
    crops = [x[:min_len] for x in crops]
    return np.mean(np.stack(crops, axis=0), axis=0).astype(np.float32)


def output_name(anchor):
    name = Path(anchor).name
    if "__0.npy" in name:
        return name.replace("__0.npy", ".npy")
    if "_0.npy" in name:
        return name.replace("_0.npy", ".npy")
    return name


def process_split(split, list_file):
    out_dir = OUT_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = [line.strip() for line in open(list_file) if line.strip()]
    out_list = OUT_LIST_DIR / f"{split}_5crop_avg.list"

    print(f"[{split}] anchors: {len(anchors)}")
    print(f"[{split}] out_dir: {out_dir}")
    print(f"[{split}] out_list: {out_list}")

    with open(out_list, "w") as f:
        for idx, anchor in enumerate(anchors):
            avg = average_5crop(anchor)
            out_path = out_dir / output_name(anchor)
            np.save(out_path, avg)
            f.write(str(out_path) + "\n")

            if (idx + 1) % 100 == 0 or idx + 1 == len(anchors):
                print(f"[{split}] {idx + 1}/{len(anchors)} {out_path.name} {avg.shape}")

    print(f"[{split}] done")


def main():
    for split, list_file in SRC_LISTS.items():
        process_split(split, list_file)


if __name__ == "__main__":
    main()
