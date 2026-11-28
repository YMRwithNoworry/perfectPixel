"""Split transparent sprite sheets and export pixel-art RGBA textures."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _as_uint8_rgba(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("image_rgba must have shape (height, width, 4)")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image_rgba must not be empty")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("image_rgba must contain numeric channel values")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("image_rgba must contain only finite channel values")
        scale = 255.0 if float(image.max()) <= 1.0 else 1.0
        image = image * scale
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _component_records(mask: np.ndarray, min_area: int) -> List[Tuple[int, int, int, int, int]]:
    """Label 4-connected foreground runs and return bounds plus pixel areas."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")

    parents: List[int] = []

    def find(label: int) -> int:
        while parents[label] != label:
            parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    previous_runs: List[Tuple[int, int, int]] = []
    all_runs: List[Tuple[int, int, int, int]] = []

    for y, row in enumerate(mask):
        padded = np.concatenate(([False], row, [False])).astype(np.int8)
        transitions = np.flatnonzero(np.diff(padded))
        current_runs: List[Tuple[int, int, int]] = []
        previous_start = 0

        for start, end in zip(transitions[::2], transitions[1::2]):
            start = int(start)
            end = int(end)
            while previous_start < len(previous_runs) and previous_runs[previous_start][1] <= start:
                previous_start += 1

            overlaps = []
            previous_index = previous_start
            while previous_index < len(previous_runs) and previous_runs[previous_index][0] < end:
                old_start, old_end, old_label = previous_runs[previous_index]
                if old_end > start:
                    overlaps.append(old_label)
                previous_index += 1

            if overlaps:
                label = overlaps[0]
                for other_label in overlaps[1:]:
                    union(label, other_label)
            else:
                label = len(parents)
                parents.append(label)

            current_runs.append((start, end, label))
            all_runs.append((y, start, end, label))

        previous_runs = current_runs

    bounds: Dict[int, List[int]] = {}
    for y, start, end, label in all_runs:
        root = find(label)
        if root not in bounds:
            bounds[root] = [y, y + 1, start, end, end - start]
        else:
            box = bounds[root]
            box[0] = min(box[0], y)
            box[1] = max(box[1], y + 1)
            box[2] = min(box[2], start)
            box[3] = max(box[3], end)
            box[4] += end - start

    records = [
        (box[0], box[1], box[2], box[3], box[4])
        for box in bounds.values()
        if box[4] >= min_area
    ]
    records.sort(key=lambda record: (record[0], record[2]))
    return records


def _component_bounds(mask: np.ndarray, min_area: int) -> List[Tuple[int, int, int, int]]:
    """Label 4-connected foreground runs and return their tight bounding boxes."""
    return [record[:4] for record in _component_records(mask, min_area)]


def _box_gap(first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]) -> float:
    """Return the Euclidean gap between two half-open bounding boxes."""
    first_top, first_bottom, first_left, first_right = first
    second_top, second_bottom, second_left, second_right = second
    horizontal = max(first_left - second_right, second_left - first_right, 0)
    vertical = max(first_top - second_bottom, second_top - first_bottom, 0)
    return float(np.hypot(horizontal, vertical))


def _reading_order(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Sort boxes by visual rows, then from left to right within each row."""
    if len(boxes) < 2:
        return list(boxes)

    heights = np.asarray([box[1] - box[0] for box in boxes], dtype=np.float32)
    row_tolerance = max(2.0, float(np.median(heights)) * 0.5)
    rows: List[Dict[str, object]] = []

    for box in sorted(boxes, key=lambda item: (item[0], item[2])):
        center_y = (box[0] + box[1]) * 0.5
        candidates = [
            (abs(center_y - float(row["center"])), index)
            for index, row in enumerate(rows)
            if abs(center_y - float(row["center"])) <= row_tolerance
        ]
        if candidates:
            _, row_index = min(candidates)
            row = rows[row_index]
            row_boxes = row["boxes"]
            assert isinstance(row_boxes, list)
            row_boxes.append(box)
            row["center"] = float(np.mean([(item[0] + item[1]) * 0.5 for item in row_boxes]))
        else:
            rows.append({"center": center_y, "boxes": [box]})

    rows.sort(key=lambda row: float(row["center"]))
    ordered: List[Tuple[int, int, int, int]] = []
    for row in rows:
        row_boxes = row["boxes"]
        assert isinstance(row_boxes, list)
        ordered.extend(sorted(row_boxes, key=lambda item: item[2]))
    return ordered


def _group_component_bounds(
    mask: np.ndarray,
    min_area: int,
    area_gap_ratio: float = 3.0,
    attach_gap_ratio: float = 0.5,
) -> List[Tuple[int, int, int, int]]:
    """Merge detached accents into nearby large sprite components.

    Transparent sprite sheets often contain horns, sparks, or particles that do
    not touch the sprite body. A clear area gap between large body components
    and smaller accents lets us identify the bodies without assuming a fixed
    sheet grid. Each accent is assigned to its nearest body when it is close
    enough to plausibly belong to that body. Unassigned accents are ignored.
    """
    records = _component_records(mask, min_area)
    if not records:
        return []

    areas = sorted((record[4] for record in records), reverse=True)
    core_area_threshold: Optional[int] = None
    for index in range(len(areas) - 1):
        larger = areas[index]
        smaller = areas[index + 1]
        if smaller > 0 and larger / smaller >= area_gap_ratio:
            core_area_threshold = larger
            break

    if core_area_threshold is None:
        return _reading_order([record[:4] for record in records])

    core_records = [record for record in records if record[4] >= core_area_threshold]
    if not core_records:
        return _reading_order([record[:4] for record in records])

    groups: Dict[int, List[int]] = {index: [] for index in range(len(core_records))}
    for record_index, record in enumerate(records):
        if record[4] >= core_area_threshold:
            continue
        box = record[:4]
        distances = [_box_gap(box, core[:4]) for core in core_records]
        nearest = int(np.argmin(distances))
        core_top, core_bottom, core_left, core_right, _ = core_records[nearest]
        core_width = core_right - core_left
        core_height = core_bottom - core_top
        max_gap = max(8.0, attach_gap_ratio * min(core_width, core_height))
        if distances[nearest] <= max_gap:
            groups[nearest].append(record_index)

    grouped_boxes: List[Tuple[int, int, int, int]] = []
    for core_index, core in enumerate(core_records):
        top, bottom, left, right, _ = core
        for record_index in groups[core_index]:
            accent = records[record_index]
            top = min(top, accent[0])
            bottom = max(bottom, accent[1])
            left = min(left, accent[2])
            right = max(right, accent[3])
        grouped_boxes.append((top, bottom, left, right))

    return _reading_order(grouped_boxes)


def _fill_transparent_rgb(rgb: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Extend nearby visible colors under transparency before grid detection."""
    height, width = visible.shape
    content_rows = np.flatnonzero(visible.any(axis=1))
    filled = rgb.copy()
    x_coords = np.arange(width)

    for y in content_rows:
        row_visible = visible[y]
        left = np.maximum.accumulate(np.where(row_visible, x_coords, -1))
        right = np.minimum.accumulate(np.where(row_visible, x_coords, width)[::-1])[::-1]
        use_left = (left >= 0) & ((right == width) | ((x_coords - left) <= (right - x_coords)))
        nearest = np.where(use_left, left, right)
        filled[y] = filled[y, nearest]

    for y in np.flatnonzero(~visible.any(axis=1)):
        nearest_row = content_rows[np.argmin(np.abs(content_rows - y))]
        filled[y] = filled[nearest_row]

    return filled


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    rows = np.minimum(((np.arange(height) + 0.5) * source_height / height).astype(int), source_height - 1)
    columns = np.minimum(((np.arange(width) + 0.5) * source_width / width).astype(int), source_width - 1)
    return image[rows[:, None], columns[None, :]]


def _fit_texture(rgba: np.ndarray, size: int) -> np.ndarray:
    height, width = rgba.shape[:2]
    scale = min(size / width, size / height)
    output_width = max(1, min(size, int(round(width * scale))))
    output_height = max(1, min(size, int(round(height * scale))))
    resized = _resize_nearest(rgba, output_height, output_width)

    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    top = (size - output_height) // 2
    left = (size - output_width) // 2
    canvas[top:top + output_height, left:left + output_width] = resized
    canvas[canvas[..., 3] == 0, :3] = 0
    return canvas


def _trim_transparent_edges(rgba: np.ndarray) -> np.ndarray:
    """Remove fully transparent outer rows and columns before fitting."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba
    visible = rgba[..., 3] > 0
    if not visible.any():
        return rgba
    rows = np.flatnonzero(visible.any(axis=1))
    columns = np.flatnonzero(visible.any(axis=0))
    return rgba[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def process_sprite_sheet(
    image_rgba: np.ndarray,
    target_size: int = 16,
    alpha_threshold: int = 0,
    min_component_area: int = 4,
    sample_method: str = "center",
    grid_size: Optional[Tuple[int, int]] = None,
    min_size: float = 4.0,
    peak_width: int = 6,
    refine_intensity: float = 0.25,
    fix_square: bool = True,
    debug: bool = False,
) -> List[np.ndarray]:
    """Split an RGBA sheet at transparent gaps and return square RGBA textures.

    Components are ordered from top to bottom, then left to right. Each result
    preserves its aspect ratio and is centered on a transparent canvas of
    ``target_size`` by ``target_size`` pixels.
    """
    if not isinstance(target_size, (int, np.integer)) or target_size < 1:
        raise ValueError("target_size must be a positive integer")
    if not isinstance(alpha_threshold, (int, np.integer)) or not 0 <= alpha_threshold <= 255:
        raise ValueError("alpha_threshold must be an integer from 0 to 255")
    if not isinstance(min_component_area, (int, np.integer)) or min_component_area < 1:
        raise ValueError("min_component_area must be a positive integer")

    rgba = _as_uint8_rgba(image_rgba)
    alpha = rgba[..., 3]
    boxes = _group_component_bounds(alpha > alpha_threshold, int(min_component_area))
    if not boxes:
        return []

    from . import get_perfect_pixel

    textures = []
    for top, bottom, left, right in boxes:
        component = rgba[top:bottom, left:right]
        visible = component[..., 3] > alpha_threshold
        rgb = _fill_transparent_rgb(component[..., :3], visible)
        component_alpha = component[..., 3].copy()
        component_alpha[~visible] = 0
        component_rgba = np.dstack((rgb, component_alpha))
        width, height, pixel_rgba = get_perfect_pixel(
            component_rgba,
            sample_method=sample_method,
            grid_size=grid_size,
            min_size=min_size,
            peak_width=peak_width,
            refine_intensity=refine_intensity,
            fix_square=fix_square,
            debug=debug,
        )
        if pixel_rgba is None or width is None or height is None:
            pixel_rgba = component_rgba
        else:
            pixel_rgba = np.asarray(pixel_rgba)
        if pixel_rgba.dtype != np.uint8:
            pixel_rgba = np.clip(np.rint(pixel_rgba), 0, 255).astype(np.uint8)
        textures.append(_fit_texture(_trim_transparent_edges(pixel_rgba), int(target_size)))

    return textures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Split a transparent sprite sheet into centered pixel-art PNG textures."
    )
    parser.add_argument("input", type=Path, help="Input PNG or other Pillow-supported image")
    parser.add_argument("output_dir", type=Path, help="Directory for the numbered sprite PNGs")
    parser.add_argument("--size", type=int, default=16, help="Square output size in pixels (default: 16)")
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=0,
        help="Treat alpha values at or below this value as transparent (default: 0)",
    )
    parser.add_argument(
        "--min-component-area",
        type=int,
        default=4,
        help="Ignore connected components smaller than this area (default: 4)",
    )
    parser.add_argument(
        "--sample-method",
        choices=("center", "median", "majority"),
        default="center",
        help="Color sampling mode used by the pixel-art algorithm",
    )
    args = parser.parse_args(argv)

    try:
        from PIL import Image
    except ImportError as error:
        raise SystemExit("Install Pillow with `py -m pip install 'perfect-pixel[images]'` to use this command.") from error

    with Image.open(args.input) as source:
        image_rgba = np.asarray(source.convert("RGBA"))
    textures = process_sprite_sheet(
        image_rgba,
        target_size=args.size,
        alpha_threshold=args.alpha_threshold,
        min_component_area=args.min_component_area,
        sample_method=args.sample_method,
    )
    if not textures:
        print("No non-transparent sprites found.")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, texture in enumerate(textures, start=1):
        Image.fromarray(texture).save(args.output_dir / "sprite_{:02d}.png".format(index))
    print("Saved {} {}x{} sprite textures to {}".format(len(textures), args.size, args.size, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
