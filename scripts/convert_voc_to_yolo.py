"""Convert a Pascal VOC annotated image folder into a YOLO train/valid/test dataset."""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# annotation code -> class name (order defines the YOLO class id)
BASE_CLASSES = {
    "Ar": "Arcellinida",
    "Do": "Digononta",
    "Eu": "Hypotrichida",
    "Mo": "Monogononta",
    "Ne": "Nematoda",
}
EXTRA_CLASSES = {
    "Op": "Peritrich_colony",
}


def voc_to_yolo_lines(xml_file, class_ids, stats):
    root = ET.parse(xml_file).getroot()
    width = float(root.find("size/width").text)
    height = float(root.find("size/height").text)

    lines = []
    for obj in root.findall("object"):
        code = obj.find("name").text.strip()
        if code not in class_ids:
            continue
        stats[code] += 1

        box = obj.find("bndbox")
        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)

        xc = (xmin + xmax) / 2 / width
        yc = (ymin + ymax) / 2 / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        lines.append(f"{class_ids[code]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def write_data_yaml(path, names):
    body = "train: train/images\nval: valid/images\ntest: test/images\n\n"
    body += f"nc: {len(names)}\n\nnames:\n"
    body += "".join(f"  - {n}\n" for n in names)
    path.write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="folder with .jpg images")
    parser.add_argument("--labels", type=Path, required=True, help="folder with VOC .xml files")
    parser.add_argument("--output", type=Path, required=True, help="output dataset folder")
    parser.add_argument("--train", type=float, default=0.7, help="train fraction")
    parser.add_argument("--val", type=float, default=0.2, help="validation fraction (test = remainder)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-peritrich", action="store_true",
                        help="add the Peritrich_colony class (code 'Op')")
    args = parser.parse_args()

    classes = dict(BASE_CLASSES)
    if args.with_peritrich:
        classes.update(EXTRA_CLASSES)
    class_ids = {code: i for i, code in enumerate(classes)}
    stats = {code: 0 for code in classes}

    images = list(args.images.glob("*.jpg"))
    random.seed(args.seed)
    random.shuffle(images)

    n_train = int(len(images) * args.train)
    n_val = int(len(images) * args.val)
    splits = {
        "train": images[:n_train],
        "valid": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split, split_images in splits.items():
        img_dir = args.output / split / "images"
        lbl_dir = args.output / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        print(f"{split}: {len(split_images)} images")

        for img in split_images:
            xml_file = args.labels / f"{img.stem}.xml"
            if not xml_file.exists():
                continue
            shutil.copy(img, img_dir / img.name)
            lines = voc_to_yolo_lines(xml_file, class_ids, stats)
            (lbl_dir / f"{img.stem}.txt").write_text("\n".join(lines))

    write_data_yaml(args.output / "data.yaml", list(classes.values()))

    print("\nObjects per class:")
    for code, count in stats.items():
        print(f"  {classes[code]:18} ({code}) {count}")
    print(f"\nDataset written to {args.output}")


if __name__ == "__main__":
    main()
