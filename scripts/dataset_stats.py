"""Print images, objects and class distribution for each split of a YOLO dataset."""

import argparse
from collections import Counter
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="folder containing data.yaml")
    args = parser.parse_args()

    names = yaml.safe_load((args.dataset / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]

    for split in ["train", "valid", "test"]:
        label_dir = args.dataset / split / "labels"
        counter = Counter()
        n_images = 0

        for txt in label_dir.glob("*.txt"):
            n_images += 1
            for line in txt.read_text().splitlines():
                line = line.strip()
                if line:
                    counter[int(line.split()[0])] += 1

        total = sum(counter.values())
        print("=" * 50)
        print(split.upper())
        print("=" * 50)
        print(f"Images  : {n_images}")
        print(f"Objects : {total}\n")
        for i, name in enumerate(names):
            n = counter[i]
            pct = n / total * 100 if total else 0
            print(f"  {name:18} {n:5d}  ({pct:6.2f}%)")
        print()


if __name__ == "__main__":
    main()
