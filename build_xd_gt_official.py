import argparse
import re
from pathlib import Path

import numpy as np


def clean_key(path):
    name = Path(path.strip()).name
    name = re.sub(r"__\d+\.npy$", "", name)
    name = re.sub(r"_\d+\.npy$", "", name)
    name = re.sub(r"\.npy$", "", name)
    return name


def load_annotations(path):
    ann = {}
    with open(path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            key = re.sub(r"\.mp4$", "", parts[0])
            nums = [int(x) for x in parts[1:]]
            if len(nums) % 2 != 0:
                raise ValueError(f"Odd number of interval values at line {line_no}: {line}")
            intervals = []
            for i in range(0, len(nums), 2):
                start, end = nums[i], nums[i + 1]
                intervals.append((start, end))
            ann[key] = intervals
    return ann


def feature_len(path):
    return np.load(path).shape[0]


def build_gt(test_list, annotations):
    ann = load_annotations(annotations)
    gt_all = []
    missing = []
    normal_count = 0
    abnormal_count = 0

    with open(test_list, "r") as f:
        paths = [line.strip() for line in f if line.strip()]

    for idx, path in enumerate(paths):
        key = clean_key(path)
        n_frames = feature_len(path) * 16
        gt = np.zeros(n_frames, dtype=np.float32)

        if "label_A" in key:
            normal_count += 1
        else:
            abnormal_count += 1
            if key not in ann:
                missing.append(key)
            else:
                for start, end in ann[key]:
                    start = max(0, start)
                    end = min(n_frames, end)
                    if end > start:
                        gt[start:end] = 1.0

        gt_all.append(gt)
        if (idx + 1) % 100 == 0 or idx + 1 == len(paths):
            print(f"{idx + 1}/{len(paths)} {key} frames={n_frames} pos={int(gt.sum())}")

    if missing:
        print("\nMissing abnormal annotations:")
        for item in missing[:100]:
            print(item)
        raise RuntimeError(f"Missing annotations for {len(missing)} abnormal videos")

    gt_all = np.concatenate(gt_all, axis=0)
    print("\nSummary")
    print("videos:", len(paths))
    print("normal videos:", normal_count)
    print("abnormal videos:", abnormal_count)
    print("gt length:", len(gt_all))
    print("positive frames:", int(gt_all.sum()))
    print("positive ratio:", float(gt_all.mean()))
    diff = np.diff(np.r_[0, gt_all.astype(np.int32), 0])
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    print("positive segments:", len(starts))
    if len(starts):
        lens = ends - starts
        print("segment length min/max/mean:", int(lens.min()), int(lens.max()), float(lens.mean()))
    return gt_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-list", default="list/test_5crop_avg.list")
    parser.add_argument("--annotations", default="list/annotations.txt")
    parser.add_argument("--out", default="list/gt-xd-official.npy")
    args = parser.parse_args()
    gt = build_gt(args.test_list, args.annotations)
    np.save(args.out, gt)
    print("saved:", args.out)


if __name__ == "__main__":
    main()
