"""Prepare compact field supervision from simulated masks and reviewed real images."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from duelbot.modeling.field_labels import FIELD_CLASSES, IGNORE_LABEL, LITE_FIELD_CLASSES, LITE_FROM_LEGACY

INPUT_SIZE = (416, 320)
PADDING = 4
REPO = Path(__file__).resolve().parents[1]


def read(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None or image.shape[:2] != INPUT_SIZE[::-1]:
        raise ValueError(f"Invalid field data: {path}")
    return image


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def remap(regions, *, simulated):
    if not np.isin(regions, [*range(len(FIELD_CLASSES)), IGNORE_LABEL]).all():
        raise ValueError("Unsupported input label ID")
    mapping = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    mapping[:len(FIELD_CLASSES)] = LITE_FROM_LEGACY
    output = mapping[regions]
    if simulated:
        # In the original simulation collector, only car and disk geometry
        # is ignored inside the image. Letterbox rows stay ignored.
        content = output[PADDING:-PADDING]
        content[regions[PADDING:-PADDING] == IGNORE_LABEL] = LITE_FIELD_CLASSES.index("other")
    return output


def align_real(image, *, mask):
    # capture_416 stretches a native 4:3 frame to 416×320. Undo the stretch
    # and match the model's existing 416×312 + 4-pixel letterbox.
    method = cv2.INTER_NEAREST_EXACT if mask else cv2.INTER_AREA
    value = IGNORE_LABEL if mask else (114, 114, 114)
    content = cv2.resize(image, (INPUT_SIZE[0], INPUT_SIZE[1] - 2*PADDING), interpolation=method)
    return cv2.copyMakeBorder(content, PADDING, PADDING, 0, 0, cv2.BORDER_CONSTANT, value=value)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def real_label_schema(root):
    metadata = root/"dataset.json"
    if not metadata.is_file():
        return FIELD_CLASSES
    spec = json.loads(metadata.read_text())
    labels = tuple(spec.get("labels", ()))
    if (labels != LITE_FIELD_CLASSES or spec.get("input_wh") != list(INPUT_SIZE)
            or spec.get("ignore_index") != IGNORE_LABEL
            or spec.get("boundary") != "wall_floor_seam"):
        raise ValueError(f"Unsupported real field annotation schema: {metadata}")
    return labels


def prepare(sim, real, output, sim_counts, real_validation):
    meta = json.loads((sim/"dataset.json").read_text())
    if (tuple(meta["labels"]) != FIELD_CLASSES or meta["schema"] != 1
            or meta["ignore"] != IGNORE_LABEL or "dataset_code_sha256" not in meta
            or meta.get("start_region") != "each 400 x 2000 mm side strip minus its goal"):
        raise ValueError("Expected original collect_field_masks simulation data")
    simulated = jsonl(sim/"samples.jsonl")
    measured = jsonl(real/"manifest.jsonl")
    real_labels = real_label_schema(real)
    observed = {r["index"] for r in measured}
    if not real_validation or real_validation - observed or observed == real_validation:
        raise ValueError("Reserve complete real capture groups for validation")
    rng = np.random.default_rng(4569)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    with (output/"samples.jsonl").open("x") as manifest:
        for split, take in sim_counts.items():
            for folder in ("images", "regions", "seam"):
                (output/split/folder).mkdir(parents=True)
            candidates = sorted((r for r in simulated if r["split"] == split), key=lambda r: r["index"])
            if not 0 < take <= len(candidates):
                raise ValueError(f"Requested {take} from {len(candidates)} simulated {split} images")
            sim_rows = [candidates[i] for i in sorted(rng.choice(len(candidates), take, replace=False))]
            real_rows = [r for r in measured if (r["index"] in real_validation) == (split == "val")]
            counts[split] = {"sim": len(sim_rows), "real": len(real_rows)}
            for domain, rows in (("sim", sim_rows), ("real", real_rows)):
                for row in rows:
                    synthetic = domain == "sim"
                    source = sim if synthetic else real
                    files = {k: f"{split}/{k}/{domain}_{row['index']:05d}{ext}"
                             for k, ext in (("images", ".jpg"), ("regions", ".png"), ("seam", ".png"))}
                    image_path = source/row["images" if synthetic else "image"]
                    regions = read(source/row["regions"], cv2.IMREAD_GRAYSCALE)
                    if synthetic or real_labels == FIELD_CLASSES:
                        regions = remap(regions, simulated=synthetic)
                    elif not np.isin(regions, [*range(len(LITE_FIELD_CLASSES)), IGNORE_LABEL]).all():
                        raise ValueError(f"Invalid compact region labels: {source/row['regions']}")
                    seam = read(source/row["seam"], cv2.IMREAD_GRAYSCALE)
                    if not np.isin(seam, (0, 1, IGNORE_LABEL)).all():
                        raise ValueError(f"Invalid wall/floor seam labels: {source/row['seam']}")
                    if synthetic:
                        shutil.copyfile(image_path, output/files["images"])
                    else:
                        write(output/files["images"], align_real(read(image_path, cv2.IMREAD_COLOR), mask=False))
                        regions, seam = align_real(regions, mask=True), align_real(seam, mask=True)
                    write(output/files["regions"], regions)
                    write(output/files["seam"], seam)
                    manifest.write(json.dumps(dict(split=split, index=row["index"], domain=domain,
                        scenario=row.get("scenario", "real"), source_image=str(image_path), **files))+"\n")
    (output/"dataset.json").write_text(json.dumps(dict(schema=2, input_hw=INPUT_SIZE[::-1],
        labels=LITE_FIELD_CLASSES, ignore=IGNORE_LABEL, seam=meta["seam"],
        splits=counts, sim_source=str(sim), real_source=str(real),
        real_source_labels=real_labels), indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim", type=Path)
    parser.add_argument("real", type=Path, help="Astra field annotation folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sim-train", type=int, default=512)
    parser.add_argument("--sim-val", type=int, default=96)
    parser.add_argument("--real-val", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(REPO):
        parser.error("Write datasets outside the repository")
    cv2.setNumThreads(1)
    prepare(args.sim.resolve(), args.real.resolve(), args.output,
            {"train": args.sim_train, "val": args.sim_val}, set(args.real_val))


if __name__ == "__main__":
    main()
