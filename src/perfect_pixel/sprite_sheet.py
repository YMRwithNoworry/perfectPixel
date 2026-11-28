"""Split transparent sprite sheets and export pixel-art RGBA textures."""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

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


def _component_bounds(mask: np.ndarray, min_area: int) -> List[Tuple[int, int, int, int]]:
    """Label 4-connected foreground runs and return their tight bounding boxes."""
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

    bounds = {}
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

    boxes = [
        (box[0], box[1], box[2], box[3])
        for box in bounds.values()
        if box[4] >= min_area
    ]
    boxes.sort(key=lambda box: (box[0], box[2]))
    return boxes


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
    boxes = _component_bounds(alpha > alpha_threshold, int(min_component_area))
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
        textures.append(_fit_texture(pixel_rgba, int(target_size)))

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
