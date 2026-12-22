"""Count annotated objects per class in a folder of Pascal VOC .xml files."""

import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="folder with VOC .xml files")
    args = parser.parse_args()

    counter = Counter()
    for xml_file in args.labels.glob("*.xml"):
        try:
            root = ET.parse(xml_file).getroot()
            for obj in root.findall("object"):
                counter[obj.find("name").text.strip()] += 1
        except Exception as e:
            print(f"Error in {xml_file.name}: {e}")

    print("\nClasses found:\n")
    for name, count in sorted(counter.items()):
        print(f"  {name:20} {count}")
    print(f"\nTotal objects: {sum(counter.values())}")


if __name__ == "__main__":
    main()
