"""Copy every image (and its VOC .xml) that contains at least one object of a given class."""

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def contains_class(xml_file, class_code):
    root = ET.parse(xml_file).getroot()
    return any(obj.find("name").text.strip() == class_code for obj in root.findall("object"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="folder with .jpg images")
    parser.add_argument("--labels", type=Path, required=True, help="folder with VOC .xml files")
    parser.add_argument("--output", type=Path, required=True, help="output folder")
    parser.add_argument("--class-code", default="Op", help="annotation code to look for")
    args = parser.parse_args()

    out_images = args.output / "images"
    out_labels = args.output / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    for xml_file in args.labels.glob("*.xml"):
        try:
            if not contains_class(xml_file, args.class_code):
                continue
            img_file = args.images / f"{xml_file.stem}.jpg"
            if img_file.exists():
                shutil.copy(img_file, out_images / img_file.name)
                shutil.copy(xml_file, out_labels / xml_file.name)
                copied += 1
        except Exception as e:
            print(f"Error in {xml_file.name}: {e}")

    print(f"Images copied: {copied}")
    print(f"Output folder: {args.output}")


if __name__ == "__main__":
    main()
