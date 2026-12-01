"""Check a three-class YOLO dataset before training."""
import argparse
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

CLASSES = ("plastic", "metal", "paper_cardboard")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LOCAL_NAME = re.compile(r"(S\d+)_([PMC]\d+|B\d+|MULTI|BG)_\d+", re.IGNORECASE)


def check_label(label, counts, errors):
    if not label.is_file():
        errors.append(f"{label}: thiếu nhãn. Với ảnh nền đã rà, tạo tệp .txt rỗng.")
        return
    try:
        lines = label.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        errors.append(f"{label}: {error}")
        return
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] not in {"0", "1", "2"}:
            errors.append(f"{label}:{line_number}: cần ID 0–2 và bốn tọa độ YOLO.")
            continue
        try:
            x, y, width, height = map(float, parts[1:])
            valid = (
                all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, width, height))
                and width > 0 and height > 0
                and width / 2 - 1e-3 <= x <= 1 - width / 2 + 1e-3
                and height / 2 - 1e-3 <= y <= 1 - height / 2 + 1e-3
            )
        except ValueError:
            valid = False
        if valid:
            counts[int(parts[0])] += 1
        else:
            errors.append(f"{label}:{line_number}: khung YOLO không hợp lệ.")


def register(identity, split, path, seen, errors):
    previous_split, previous_path = seen.setdefault(identity, (split, path))
    if previous_split != split:
        errors.append(f"{identity} xuất hiện ở {previous_split} và {split}: {previous_path} | {path}")


def check_dataset(root):
    errors, seen = [], {}
    for split in SPLITS:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        images = sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            errors.append(f"{image_dir}: chưa có ảnh.")
        counts = Counter()
        expected_labels = set()
        for image in images:
            label = label_dir / image.relative_to(image_dir).with_suffix(".txt")
            if label in expected_labels:
                errors.append(f"{image}: nhiều ảnh cùng tên gốc trong một thư mục.")
            else:
                check_label(label, counts, errors)
                expected_labels.add(label)
            data = image.read_bytes()
            if not data:
                errors.append(f"{image}: tệp ảnh rỗng.")
                continue
            register(hashlib.sha256(data).hexdigest(), split, image, seen, errors)
            match = LOCAL_NAME.fullmatch(image.stem)
            if match:
                session, sample = (part.upper() for part in match.groups())
                register(session, split, image, seen, errors)
                if sample not in {"MULTI", "BG"}:
                    register(sample, split, image, seen, errors)
        for orphan in sorted(set(label_dir.rglob("*.txt")) - expected_labels):
            errors.append(f"{orphan}: nhãn không có ảnh tương ứng.")
        for class_id, name in enumerate(CLASSES):
            minimum = 30 if split == "test" else 1
            if counts[class_id] < minimum:
                errors.append(f"{split}: {name} có {counts[class_id]} khung hợp lệ, mốc {minimum}.")
        totals = ", ".join(f"{name}={counts[i]}" for i, name in enumerate(CLASSES))
        print(f"{split}: {len(images)} ảnh, {totals}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Thư mục chứa images/ và labels/.")
    args = parser.parse_args()
    errors = check_dataset(args.dataset)
    for error in errors:
        print(error)
    print(f"Số vấn đề: {len(errors)}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
