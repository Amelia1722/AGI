from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import cmn_sr_v9 as v9

Grid = npt.NDArray[np.int64]
Example = tuple[Grid, Grid]
Argument = int | str
ScalableAGI = v9.ScalableAGI
MemoryManager = v9.MemoryManager
WorldModel = v9.WorldModel
EmbodimentLoop = v9.EmbodimentLoop
DEVICE = v9.DEVICE


def grid(value: npt.ArrayLike, max_side: int = 30) -> Grid:
    array = np.asarray(value)
    if array.ndim != 2 or not 1 <= min(array.shape) <= max(array.shape) <= max_side:
        raise ValueError("Expected a nonempty rectangular ARC grid")
    if array.dtype.kind not in "iu" or bool(((array < 0) | (array > 9)).any()):
        raise ValueError("ARC colors must be integers 0..9")
    return array.astype(np.int64, copy=True)


def background(array: Grid) -> int:
    return int(np.bincount(array.ravel(), minlength=10).argmax())


def color_arg(array: Grid, color: Argument) -> int:
    return background(array) if color == "bg" else int(color)


@dataclass(frozen=True)
class Object:
    cells: tuple[tuple[int, int], ...]
    top: int
    left: int
    bottom: int
    right: int
    colors: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.cells)


def objects(
    array: Grid, connectivity: int = 4, monochrome: bool = False
) -> list[Object]:
    bg = background(array)
    seen: set[tuple[int, int]] = set()
    result: list[Object] = []
    offsets: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        offsets += ((-1, -1), (-1, 1), (1, -1), (1, 1))
    height, width = array.shape
    for row, col in zip(*np.nonzero(array != bg)):
        root = int(row), int(col)
        if root in seen:
            continue
        pending, cells = [root], []
        seen.add(root)
        while pending:
            r, c = pending.pop()
            cells.append((r, c))
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < height and 0 <= nc < width) or (nr, nc) in seen:
                    continue
                if array[nr, nc] == bg or (monochrome and array[nr, nc] != array[r, c]):
                    continue
                seen.add((nr, nc))
                pending.append((nr, nc))
        rows, cols = zip(*cells)
        colors = tuple(sorted({int(array[r, c]) for r, c in cells}))
        result.append(
            Object(tuple(cells), min(rows), min(cols), max(rows), max(cols), colors)
        )
    return result


def _crop(array: Grid, color: Argument = "bg", select: bool = False) -> Grid:
    target = color_arg(array, color)
    locations = np.argwhere(array == target if select else array != target)
    if not len(locations):
        raise ValueError("Nothing to crop")
    top, left = locations.min(axis=0)
    bottom, right = locations.max(axis=0)
    return array[top : bottom + 1, left : right + 1].copy()


@dataclass(frozen=True)
class Operation:
    op: str
    args: tuple[Argument, ...] = ()


@dataclass(frozen=True)
class Program:
    steps: tuple[Operation, ...] = ()

    def encode(self) -> list[dict[str, object]]:
        return [{"op": step.op, "args": list(step.args)} for step in self.steps]

    @property
    def complexity(self) -> int:
        return len(self.steps) + sum(
            len(str(a)) // 100 for s in self.steps for a in s.args
        )


# Arity is checked before execution. Arguments are further validated by each operation.
ARITIES: dict[str, tuple[int, ...]] = {
    "identity": (0,),
    "rotate": (1,),
    "flip": (1,),
    "transpose": (0,),
    "crop": (0, 1),
    "crop_color": (1,),
    "strip": (0,),
    "compress": (0,),
    "upscale": (2,),
    "downscale": (2,),
    "tile": (2,),
    "mirror_tile": (3,),
    "replace": (2,),
    "map_colors": (10,),
    "keep_color": (1,),
    "select_object": (3,),
    "remove_object": (3,),
    "isolate_object": (3,),
    "fill_holes": (1,),
    "connect": (2,),
    "extend": (2,),
    "gravity": (1,),
    "symmetry": (1,),
    "outline": (1,),
    "dilate": (1,),
    "denoise": (0,),
    "translate": (2,),
    "panel": (3,),
    "combine_panels": (4,),
    "count": (2,),
    "sort_rows": (1,),
    "sort_objects": (2,),
    "draw_boxes": (2,),
    "fill_rectangles": (1,),
    "repeat_pattern": (2,),
    "fractal": (1,),
    "crop_frame": (1,),
    "recolor_size": (3,),
    "local_rule": (1,),
    "object_rule": (2,),
    "periodic_rule": (3,),
    "scale_mask": (1,),
    "complete_rows": (1,),
    "copy_to_markers": (1,),
    "tile_transforms": (3,),
    "region_classifier": (1,),
}


def parse_program(value: object) -> Program:
    if not isinstance(value, list) or len(value) > 8:
        raise ValueError("A program is a JSON list of at most eight operations")
    steps = []
    for item in value:
        if not isinstance(item, dict) or set(item) - {"op", "args"}:
            raise ValueError("Invalid operation object")
        op, args = item.get("op"), item.get("args", [])
        if not isinstance(op, str) or op not in ARITIES or not isinstance(args, list):
            raise ValueError("Unknown operation")
        if len(args) not in ARITIES[op] or any(type(a) not in (int, str) for a in args):
            raise ValueError("Invalid operation arguments")
        if any(
            (isinstance(a, int) and abs(a) > 1000)
            or (isinstance(a, str) and len(a) > 50_000)
            for a in args
        ):
            raise ValueError("Operation argument exceeds resource limits")
        if op in ("select_object", "remove_object", "isolate_object") and (
            args[1] not in (4, 8) or args[2] not in (0, 1)
        ):
            raise ValueError(
                f"{op} needs [selector, connectivity 4 or 8, monochrome 0 or 1]"
            )
        steps.append(Operation(op, tuple(args)))
    return Program(tuple(steps))


def _select(array: Grid, selector: str, connectivity: int, mono: bool) -> Object:
    found = objects(array, connectivity, mono)
    if not found:
        raise ValueError("No foreground objects")
    keys: dict[str, Callable[[Object], object]] = {
        "largest": lambda o: (-o.size, o.top, o.left),
        "smallest": lambda o: (o.size, o.top, o.left),
        "top": lambda o: (o.top, o.left),
        "bottom": lambda o: (-o.bottom, o.left),
        "left": lambda o: (o.left, o.top),
        "right": lambda o: (-o.right, o.top),
        "most_colors": lambda o: (-len(o.colors), -o.size),
        "least_colors": lambda o: (len(o.colors), -o.size),
        "widest": lambda o: (o.left - o.right, -o.size),
        "tallest": lambda o: (o.top - o.bottom, -o.size),
    }
    if selector not in keys:
        raise ValueError("Unknown object selector")
    # All keys return tuples of integers; keep this explicit for static typing.
    return min(found, key=lambda obj: cast(tuple[int, ...], keys[selector](obj)))


def _panels(array: Grid, axis: int, count: int) -> list[Grid]:
    if axis not in (0, 1) or not 2 <= count <= 9:
        raise ValueError("Invalid panel split")
    length = array.shape[axis]
    if length % count == 0:
        return [part.copy() for part in np.split(array, count, axis=axis)]
    if (length - count + 1) % count:
        raise ValueError("Panels have unequal sizes")
    size = (length - count + 1) // count
    return [
        array[i * (size + 1) : i * (size + 1) + size, :].copy()
        if axis == 0
        else array[:, i * (size + 1) : i * (size + 1) + size].copy()
        for i in range(count)
    ]


class ProgramExecutor:
    """Bounded interpreter for a finite JSON DSL; never executes model-supplied Python."""

    def __init__(self, cache_size: int = 4096) -> None:
        self.cache_size = cache_size
        self.cache: OrderedDict[tuple[Operation, tuple[int, ...], bytes], Grid] = (
            OrderedDict()
        )

    def execute(self, program: Program, input_grid: Grid) -> Grid:
        # Validate even manually constructed programs, not only JSON responses.
        parse_program(program.encode())
        value = grid(input_grid)
        for step in program.steps:
            value = self.apply(step, value)
        return grid(value)

    def apply(self, step: Operation, array: Grid) -> Grid:
        key = step, array.shape, array.tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].copy()
        result = grid(self._apply(step, array), max_side=30)
        if self.cache_size > 0:
            frozen = result.copy()
            frozen.flags.writeable = False
            self.cache[key] = frozen
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return result

    def _apply(self, step: Operation, a: Grid) -> Grid:
        op, args = step.op, step.args
        out = a.copy()
        bg = background(a)
        height, width = a.shape
        if op == "identity":
            return out
        if op == "rotate":
            return np.rot90(a, int(args[0]) % 4).copy()
        if op == "flip":
            axis = int(args[0])
            if axis not in (0, 1):
                raise ValueError("Invalid flip axis")
            return np.flip(a, axis).copy()
        if op == "transpose":
            return a.T.copy()
        if op in ("crop", "crop_color"):
            return _crop(a, args[0] if args else "bg", op == "crop_color")
        if op == "strip":
            return a[np.any(a != bg, axis=1)][:, np.any(a != bg, axis=0)].copy()
        if op == "compress":
            rows = [0] + [
                i for i in range(1, height) if not np.array_equal(a[i], a[i - 1])
            ]
            cols = [0] + [
                i for i in range(1, width) if not np.array_equal(a[:, i], a[:, i - 1])
            ]
            return a[np.ix_(rows, cols)].copy()
        if op in ("upscale", "tile", "mirror_tile"):
            fy, fx = int(args[0]), int(args[1])
            if min(fy, fx) < 1 or height * fy > 30 or width * fx > 30:
                raise ValueError("Expansion exceeds grid limit")
            if op == "upscale":
                return a.repeat(fy, 0).repeat(fx, 1)
            if op == "tile":
                return np.tile(a, (fy, fx))
            mode = str(args[2])
            if mode not in ("alternating", "horizontal", "vertical"):
                raise ValueError("Invalid mirror tiling")
            return np.concatenate(
                [
                    np.concatenate(
                        [
                            np.flip(
                                a,
                                tuple(
                                    axis
                                    for axis, flag in (
                                        (0, r % 2 and mode != "horizontal"),
                                        (1, c % 2 and mode != "vertical"),
                                    )
                                    if flag
                                ),
                            )
                            for c in range(fx)
                        ],
                        axis=1,
                    )
                    for r in range(fy)
                ],
                axis=0,
            )
        if op == "downscale":
            factor, mode = int(args[0]), str(args[1])
            if (
                factor < 1
                or height % factor
                or width % factor
                or mode not in ("sample", "majority", "foreground")
            ):
                raise ValueError("Invalid downscale")
            if mode == "sample":
                return a[::factor, ::factor].copy()
            result = np.zeros((height // factor, width // factor), dtype=np.int64)
            for r in range(result.shape[0]):
                for c in range(result.shape[1]):
                    counts = np.bincount(
                        a[
                            r * factor : (r + 1) * factor, c * factor : (c + 1) * factor
                        ].ravel(),
                        minlength=10,
                    )
                    if mode == "foreground":
                        counts[bg] = 0
                    result[r, c] = counts.argmax() if counts.any() else bg
            return result
        if op == "replace":
            source, target = color_arg(a, args[0]), int(args[1])
            out[a == source] = target
            return out
        if op == "map_colors":
            return np.asarray(args, dtype=np.int64)[a]
        if op == "keep_color":
            out[a != int(args[0])] = bg
            return out
        if op in ("select_object", "remove_object", "isolate_object"):
            obj = _select(a, str(args[0]), int(args[1]), bool(int(args[2])))
            if op == "select_object":
                return a[obj.top : obj.bottom + 1, obj.left : obj.right + 1].copy()
            if op == "isolate_object":
                out.fill(bg)
            for r, c in obj.cells:
                out[r, c] = bg if op == "remove_object" else a[r, c]
            return out
        if op == "fill_holes":
            reached: set[tuple[int, int]] = set()
            pending = [
                (r, c)
                for r in range(height)
                for c in range(width)
                if (r in (0, height - 1) or c in (0, width - 1)) and a[r, c] == bg
            ]
            while pending:
                r, c = pending.pop()
                if (r, c) in reached:
                    continue
                reached.add((r, c))
                pending.extend(
                    (nr, nc)
                    for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                    if 0 <= nr < height
                    and 0 <= nc < width
                    and a[nr, nc] == bg
                    and (nr, nc) not in reached
                )
            for r, c in zip(*np.nonzero(a == bg)):
                if (int(r), int(c)) not in reached:
                    out[r, c] = int(args[0])
            return out
        if op in ("connect", "extend"):
            direction, paint = str(args[0]), args[1]
            directions = {
                "horizontal": ((0, 1),),
                "vertical": ((1, 0),),
                "diagonal": ((1, 1), (1, -1)),
                "all": ((0, 1), (1, 0), (1, 1), (1, -1)),
            }
            if direction not in directions:
                raise ValueError("Unknown line direction")
            for color in np.unique(a):
                if color == bg:
                    continue
                target = int(color) if paint == "same" else int(paint)
                for r, c in zip(*np.nonzero(a == color)):
                    for dr, dc in directions[direction]:
                        nr, nc = int(r + dr), int(c + dc)
                        between: list[tuple[int, int]] = []
                        while 0 <= nr < height and 0 <= nc < width:
                            if a[nr, nc] == color:
                                for br, bc in between:
                                    out[br, bc] = target
                                break
                            if a[nr, nc] != bg:
                                break
                            between.append((nr, nc))
                            nr, nc = nr + dr, nc + dc
                        if op == "extend":
                            for sign in (-1, 1):
                                nr, nc = int(r + dr * sign), int(c + dc * sign)
                                while (
                                    0 <= nr < height
                                    and 0 <= nc < width
                                    and a[nr, nc] == bg
                                ):
                                    out[nr, nc] = target
                                    nr, nc = nr + dr * sign, nc + dc * sign
            return out
        if op == "gravity":
            direction = str(args[0])
            if direction not in ("up", "down", "left", "right"):
                raise ValueError("Invalid gravity direction")
            transpose = direction in ("left", "right")
            work = a.T if transpose else a
            result = np.full_like(work, bg)
            for col in range(work.shape[1]):
                values = work[:, col][work[:, col] != bg]
                start = (
                    0 if direction in ("up", "left") else work.shape[0] - len(values)
                )
                result[start : start + len(values), col] = values
            return result.T.copy() if transpose else result
        if op == "symmetry":
            mode = str(args[0])
            variants: list[Grid] = []
            if mode in ("vertical", "both"):
                variants.append(np.flip(a, 0))
            if mode in ("horizontal", "both"):
                variants.append(np.flip(a, 1))
            if mode in ("diagonal", "all") and height == width:
                variants.extend((a.T, np.rot90(a), np.rot90(a, 2), np.rot90(a, 3)))
            if not variants:
                raise ValueError("Invalid symmetry")
            for variant in variants:
                mask = (out == bg) & (variant != bg)
                out[mask] = variant[mask]
            return out
        if op in ("outline", "dilate", "denoise"):
            paint = int(args[0]) if args else bg
            padded = np.pad(a, 1, constant_values=bg)
            neighbors = [
                padded[1 + dr : 1 + dr + height, 1 + dc : 1 + dc + width]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            ]
            occupied = sum((part != bg).astype(np.int64) for part in neighbors)
            if op == "outline":
                out[(a != bg) & (occupied < 4)] = paint
                out[(a != bg) & (occupied == 4)] = bg
            elif op == "denoise":
                out[(a != bg) & (occupied == 0)] = bg
            else:
                out[(a == bg) & (occupied > 0)] = paint
            return out
        if op == "translate":
            dr, dc = int(args[0]), int(args[1])
            if abs(dr) >= height or abs(dc) >= width:
                raise ValueError("Translation removes entire grid")
            out.fill(bg)
            out[
                max(0, dr) : min(height, height + dr),
                max(0, dc) : min(width, width + dc),
            ] = a[
                max(0, -dr) : min(height, height - dr),
                max(0, -dc) : min(width, width - dc),
            ]
            return out
        if op in ("panel", "combine_panels"):
            parts = _panels(a, int(args[0]), int(args[1]))
            if op == "panel":
                return parts[int(args[2])].copy()
            masks = np.stack([part != bg for part in parts])
            mode, paint = str(args[2]), int(args[3])
            if mode == "overlay":
                result = np.full_like(parts[0], bg)
                for part in parts:
                    result[part != bg] = part[part != bg]
                return result
            counts = masks.sum(axis=0)
            selectors = {
                "and": counts == len(parts),
                "or": counts > 0,
                "xor": counts % 2 == 1,
                "nor": counts == 0,
                "difference": masks[0] & ~masks[1],
            }
            if mode not in selectors:
                raise ValueError("Invalid Boolean panel operation")
            return np.where(selectors[mode], paint, bg).astype(np.int64)
        if op == "count":
            selector, paint = str(args[0]), int(args[1])
            count = (
                len(objects(a))
                if selector == "objects"
                else int(np.count_nonzero(a != bg))
            )
            if not 1 <= count <= 30:
                raise ValueError("Count outside ARC grid limits")
            return np.full((1, count), paint, dtype=np.int64)
        if op == "sort_rows":
            axis = int(args[0])
            if axis not in (0, 1):
                raise ValueError("Invalid sort axis")
            return np.sort(a, axis=axis)
        if op == "sort_objects":
            direction, gap = str(args[0]), int(args[1])
            found = sorted(objects(a), key=lambda obj: -obj.size)
            if (
                not found
                or direction not in ("horizontal", "vertical")
                or not 0 <= gap <= 3
            ):
                raise ValueError("Invalid object sort")
            crops = [a[o.top : o.bottom + 1, o.left : o.right + 1] for o in found]
            h = (
                max(x.shape[0] for x in crops)
                if direction == "horizontal"
                else sum(x.shape[0] for x in crops) + gap * (len(crops) - 1)
            )
            w = (
                sum(x.shape[1] for x in crops) + gap * (len(crops) - 1)
                if direction == "horizontal"
                else max(x.shape[1] for x in crops)
            )
            if max(h, w) > 30:
                raise ValueError("Sorted objects exceed grid limit")
            result = np.full((h, w), bg, dtype=np.int64)
            offset = 0
            for crop in crops:
                r, c = (0, offset) if direction == "horizontal" else (offset, 0)
                result[r : r + crop.shape[0], c : c + crop.shape[1]] = crop
                offset += crop.shape[1 if direction == "horizontal" else 0] + gap
            return result
        if op in ("draw_boxes", "fill_rectangles"):
            paint = int(args[0])
            for obj in objects(a, 4, op == "fill_rectangles"):
                if op == "fill_rectangles" or (len(args) > 1 and args[1] == "filled"):
                    out[obj.top : obj.bottom + 1, obj.left : obj.right + 1] = paint
                else:
                    out[obj.top : obj.bottom + 1, [obj.left, obj.right]] = paint
                    out[[obj.top, obj.bottom], obj.left : obj.right + 1] = paint
            return out
        if op == "repeat_pattern":
            target_h, target_w = int(args[0]), int(args[1])
            if not 1 <= target_h <= 30 or not 1 <= target_w <= 30:
                raise ValueError("Invalid pattern dimensions")
            for py in range(1, height + 1):
                for px in range(1, width + 1):
                    pattern = np.full((py, px), bg, dtype=np.int64)
                    valid = True
                    for r, c in zip(*np.nonzero(a != bg)):
                        previous = pattern[r % py, c % px]
                        if previous not in (bg, a[r, c]):
                            valid = False
                            break
                        pattern[r % py, c % px] = a[r, c]
                    if (
                        valid
                        and np.count_nonzero(pattern != bg)
                        >= np.count_nonzero(a != bg) / 2
                    ):
                        return np.tile(
                            pattern,
                            (math.ceil(target_h / py), math.ceil(target_w / px)),
                        )[:target_h, :target_w]
            return np.tile(
                a, (math.ceil(target_h / height), math.ceil(target_w / width))
            )[:target_h, :target_w]
        if op in ("fractal", "scale_mask"):
            if height * height > 30 or width * width > 30:
                raise ValueError("Fractal exceeds grid limit")
            paint = args[0]
            result = np.full((height * height, width * width), bg, dtype=np.int64)
            for r, c in zip(*np.nonzero(a != bg)):
                block = (
                    a
                    if op == "fractal"
                    else np.full_like(
                        a, int(a[r, c]) if paint == "same" else int(paint)
                    )
                )
                result[r * height : (r + 1) * height, c * width : (c + 1) * width] = (
                    block
                )
            return result
        if op == "crop_frame":
            target = int(args[0])
            frame_rows, frame_cols = np.nonzero(a == target)
            if not len(frame_rows):
                raise ValueError("No frame")
            return a[
                frame_rows.min() + 1 : frame_rows.max(),
                frame_cols.min() + 1 : frame_cols.max(),
            ].copy()
        if op == "recolor_size":
            size, small, large = map(int, args)
            for obj in objects(a, 4, True):
                for r, c in obj.cells:
                    out[r, c] = small if obj.size <= size else large
            return out
        if op == "local_rule":
            table = json.loads(str(args[0]))
            if not isinstance(table, dict) or len(table) > 1200:
                raise ValueError("Invalid local rule table")
            padded = np.pad(a, 1, constant_values=10)
            for r in range(height):
                for c in range(width):
                    key = ",".join(
                        str(int(x)) for x in padded[r : r + 3, c : c + 3].ravel()
                    )
                    out[r, c] = int(table.get(key, int(a[r, c])))
            return out
        if op == "object_rule":
            feature, encoded = str(args[0]), str(args[1])
            table = json.loads(encoded)
            if not isinstance(table, dict) or feature not in (
                "size",
                "width",
                "height",
                "colors",
            ):
                raise ValueError("Invalid object rule")
            for obj in objects(a, 4, True):
                value = {
                    "size": obj.size,
                    "width": obj.right - obj.left + 1,
                    "height": obj.bottom - obj.top + 1,
                    "colors": len(obj.colors),
                }[feature]
                rule_color = table.get(str(value))
                if rule_color is not None:
                    for r, c in obj.cells:
                        out[r, c] = int(rule_color)
            return out
        if op == "periodic_rule":
            py, px, encoded = int(args[0]), int(args[1]), str(args[2])
            if not 1 <= py <= 10 or not 1 <= px <= 10:
                raise ValueError("Invalid period")
            table = json.loads(encoded)
            if not isinstance(table, dict):
                raise ValueError("Invalid periodic rule")
            for r in range(height):
                for c in range(width):
                    out[r, c] = int(
                        table.get(f"{r % py},{c % px},{a[r, c]}", int(a[r, c]))
                    )
            return out
        if op == "complete_rows":
            axis = int(args[0])
            work = a.T if axis else a
            result = work.copy()
            for row in range(work.shape[0]):
                colors = work[row][work[row] != bg]
                if len(colors) and np.all(colors == colors[0]):
                    result[row].fill(colors[0])
            return result.T.copy() if axis else result
        if op == "copy_to_markers":
            marker = int(args[0])
            found = [o for o in objects(a) if o.size > 1]
            if not found:
                raise ValueError("No template object")
            template = max(found, key=lambda obj: obj.size)
            crop = a[
                template.top : template.bottom + 1, template.left : template.right + 1
            ]
            for r, c in zip(*np.nonzero(a == marker)):
                if r + crop.shape[0] <= height and c + crop.shape[1] <= width:
                    region = out[r : r + crop.shape[0], c : c + crop.shape[1]]
                    region[crop != bg] = crop[crop != bg]
            return out
        if op == "tile_transforms":
            fy, fx, encoded = int(args[0]), int(args[1]), str(args[2])
            pattern = json.loads(encoded)
            if min(fy, fx) < 1 or fy * height > 30 or fx * width > 30:
                raise ValueError("Invalid transformed tile dimensions")
            if (
                not isinstance(pattern, list)
                or len(pattern) != fy * fx
                or any(type(x) is not int or not 0 <= x <= 8 for x in pattern)
            ):
                raise ValueError("Invalid transformed tile pattern")
            variants = dihedral(a) + [np.full_like(a, bg)]
            if any(variants[index].shape != a.shape for index in pattern):
                raise ValueError("Transposed tile dimensions do not match")
            return np.concatenate(
                [
                    np.concatenate(
                        [variants[pattern[r * fx + c]] for c in range(fx)], axis=1
                    )
                    for r in range(fy)
                ],
                axis=0,
            )
        if op == "region_classifier":
            tree = validate_tree(json.loads(str(args[0])))
            for component in color_regions(a):
                features = region_features(a, component)
                leaf = tree
                while isinstance(leaf, dict):
                    leaf = cast(
                        Tree,
                        (
                            leaf["left"]
                            if features[cast(int, leaf["feature"])]
                            <= cast(float, leaf["threshold"])
                            else leaf["right"]
                        ),
                    )
                if leaf:
                    for r, c in component.cells:
                        out[r, c] = leaf - 1
            return out
        raise ValueError(f"Unsupported operation: {op}")


def dihedral(a: Grid) -> list[Grid]:
    return [
        a,
        *(np.rot90(a, k) for k in (1, 2, 3)),
        a[:, ::-1],
        a[::-1],
        a.T,
        a.T[::-1, ::-1],
    ]


def color_regions(a: Grid) -> list[Object]:
    found = []
    for color in np.unique(a):
        mask = np.where(a == color, 1, 0).astype(np.int64)
        # Components of a dense foreground must not be mistaken for background.
        padded = np.pad(mask, max(a.shape), constant_values=0)
        for obj in objects(padded, 4, True):
            pad = max(a.shape)
            cells = tuple((r - pad, c - pad) for r, c in obj.cells)
            found.append(
                Object(
                    cells,
                    obj.top - pad,
                    obj.left - pad,
                    obj.bottom - pad,
                    obj.right - pad,
                    (int(color),),
                )
            )
    return found


def region_features(a: Grid, region: Object) -> tuple[float, ...]:
    color = region.colors[0]
    neighbors: set[int] = set()
    for r, c in region.cells:
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < a.shape[0] and 0 <= nc < a.shape[1] and a[nr, nc] != color:
                neighbors.add(int(a[nr, nc]))
    width, height = region.right - region.left + 1, region.bottom - region.top + 1
    return (
        float(color),
        float(color == background(a)),
        float(region.size),
        float(width),
        float(height),
        float(
            region.top == 0
            or region.left == 0
            or region.bottom == a.shape[0] - 1
            or region.right == a.shape[1] - 1
        ),
        region.size / (width * height),
        float(len(neighbors)),
        float(width == height),
    )


Tree = int | dict[str, object]


def validate_tree(value: object, depth: int = 0) -> Tree:
    if depth > 4:
        raise ValueError("Classifier exceeds bounded tree depth")
    if type(value) is int and 0 <= value <= 10:
        return value
    if not isinstance(value, dict) or set(value) != {
        "feature",
        "threshold",
        "left",
        "right",
    }:
        raise ValueError("Invalid region decision tree")
    feature, threshold = value["feature"], value["threshold"]
    if (
        type(feature) is not int
        or not 0 <= feature < 9
        or type(threshold) not in (int, float)
        or not math.isfinite(threshold)
    ):
        raise ValueError("Invalid region decision condition")
    return {
        "feature": feature,
        "threshold": threshold,
        "left": validate_tree(value["left"], depth + 1),
        "right": validate_tree(value["right"], depth + 1),
    }


def fit_tree(
    features: npt.NDArray[np.float64], labels: npt.NDArray[np.int64], depth: int = 0
) -> Tree | None:
    if np.all(labels == labels[0]):
        return int(labels[0])
    if depth >= 4:
        return None
    choices: list[tuple[float, int, float, npt.NDArray[np.bool_]]] = []
    for feature in (1, 5, 8, 2, 3, 4, 6, 7, 0):
        values = np.unique(features[:, feature])
        for threshold in ((values[:-1] + values[1:]) / 2)[:60]:
            mask = features[:, feature] <= threshold
            impurity = 0.0
            for subset in (labels[mask], labels[~mask]):
                counts = np.bincount(subset, minlength=11)
                impurity += len(subset) * (
                    1 - float(np.square(counts / len(subset)).sum())
                )
            choices.append((impurity, feature, float(threshold), mask))
    for _, feature, split_threshold, mask in sorted(choices, key=lambda x: x[0])[:4]:
        left, right = (
            fit_tree(features[mask], labels[mask], depth + 1),
            fit_tree(features[~mask], labels[~mask], depth + 1),
        )
        if left is not None and right is not None:
            return {
                "feature": feature,
                "threshold": split_threshold,
                "left": left,
                "right": right,
            }
    return None


def learned_structures(examples: Sequence[Example]) -> list[Operation]:
    result = []
    ratios = {
        (b.shape[0] // a.shape[0], b.shape[1] // a.shape[1])
        for a, b in examples
        if b.shape[0] % a.shape[0] == 0 and b.shape[1] % a.shape[1] == 0
    }
    if len(ratios) == 1:
        fy, fx = next(iter(ratios))
        if (
            1 <= fy <= 10
            and 1 <= fx <= 10
            and fy * fx > 1
            and all(b.shape == (a.shape[0] * fy, a.shape[1] * fx) for a, b in examples)
        ):
            pattern = []
            for row in range(fy):
                for col in range(fx):
                    possible = set(range(9))
                    for a, b in examples:
                        variants = dihedral(a) + [np.full_like(a, background(a))]
                        tile = b[
                            row * a.shape[0] : (row + 1) * a.shape[0],
                            col * a.shape[1] : (col + 1) * a.shape[1],
                        ]
                        possible &= {
                            i
                            for i, candidate in enumerate(variants)
                            if np.array_equal(candidate, tile)
                        }
                    if not possible:
                        break
                    pattern.append(min(possible))
            if len(pattern) == fy * fx:
                result.append(
                    Operation("tile_transforms", (fy, fx, json.dumps(pattern)))
                )
    if all(a.shape == b.shape for a, b in examples):
        features, labels = [], []
        valid = True
        for a, b in examples:
            for region in color_regions(a):
                colors = {int(b[r, c]) for r, c in region.cells}
                if len(colors) != 1:
                    valid = False
                    break
                target = next(iter(colors))
                labels.append(0 if target == region.colors[0] else target + 1)
                features.append(region_features(a, region))
        if valid and features:
            tree = fit_tree(
                np.asarray(features, dtype=np.float64),
                np.asarray(labels, dtype=np.int64),
            )
            if tree is not None:
                result.append(
                    Operation(
                        "region_classifier", (json.dumps(tree, separators=(",", ":")),)
                    )
                )
    return result


@dataclass(frozen=True)
class Verification:
    exact: int
    total: int
    pixel_accuracy: float
    shape_accuracy: float
    errors: tuple[str, ...] = ()

    @property
    def verified(self) -> bool:
        return self.total > 0 and self.exact == self.total

    @property
    def score(self) -> float:
        return (
            100 * self.exact / max(1, self.total)
            + 10 * self.pixel_accuracy
            + self.shape_accuracy
        )


class ProgramVerifier:
    def __init__(self, executor: ProgramExecutor) -> None:
        self.executor = executor

    def verify(self, program: Program, examples: Sequence[Example]) -> Verification:
        predictions: list[Grid | None] = []
        errors = []
        for index, (input_grid, _) in enumerate(examples):
            try:
                predictions.append(self.executor.execute(program, input_grid))
            except (
                ValueError,
                IndexError,
                TypeError,
                KeyError,
                OverflowError,
            ) as error:
                predictions.append(None)
                errors.append(f"Example {index}: {type(error).__name__}: {error}")
        result = self.compare(predictions, examples)
        return Verification(
            result.exact,
            result.total,
            result.pixel_accuracy,
            result.shape_accuracy,
            tuple(errors) + result.errors,
        )

    @staticmethod
    def compare(
        predictions: Sequence[Grid | None], examples: Sequence[Example]
    ) -> Verification:
        exact, shape, accuracy = 0, 0, 0.0
        errors = []
        for index, (prediction, (_, expected)) in enumerate(zip(predictions, examples)):
            if prediction is None:
                continue
            if prediction.shape != expected.shape:
                errors.append(
                    f"Example {index}: predicted shape {prediction.shape}, expected {expected.shape}"
                )
                continue
            shape += 1
            matches = prediction == expected
            accuracy += float(matches.mean())
            exact += int(matches.all())
            if not matches.all():
                mismatch = np.argwhere(~matches)[:4]
                errors.append(
                    f"Example {index}: {int((~matches).sum())} wrong cells; "
                    + str(
                        [
                            (int(r), int(c), int(prediction[r, c]), int(expected[r, c]))
                            for r, c in mismatch.tolist()
                        ]
                    )
                )
        count = len(examples)
        return Verification(
            exact, count, accuracy / max(1, count), shape / max(1, count), tuple(errors)
        )


def fit_color_map(
    predictions: Sequence[Grid], targets: Sequence[Grid]
) -> Operation | None:
    if any(a.shape != b.shape for a, b in zip(predictions, targets)):
        return None
    mapping = np.arange(10)
    for color in range(10):
        values = [b[a == color] for a, b in zip(predictions, targets)]
        unique = np.unique(np.concatenate(values))
        if len(unique) > 1:
            return None
        if len(unique):
            mapping[color] = unique[0]
    return Operation("map_colors", tuple(int(x) for x in mapping))


def learned_operations(examples: Sequence[Example]) -> list[Operation]:
    if not examples:
        return []
    result: list[Operation] = learned_structures(examples)
    if any(a.shape != b.shape for a, b in examples):
        return result
    local: dict[str, int] = {}
    conflicts: set[str] = set()
    for a, b in examples:
        padded = np.pad(a, 1, constant_values=10)
        for r in range(a.shape[0]):
            for c in range(a.shape[1]):
                key = ",".join(
                    str(int(x)) for x in padded[r : r + 3, c : c + 3].ravel()
                )
                if key in local and local[key] != b[r, c]:
                    conflicts.add(key)
                local[key] = int(b[r, c])
    if not conflicts and len(local) <= 1200:
        result.append(
            Operation(
                "local_rule",
                (json.dumps(local, sort_keys=True, separators=(",", ":")),),
            )
        )
    for feature in ("size", "width", "height", "colors"):
        table: dict[str, int] = {}
        valid = True
        for a, b in examples:
            bg = background(a)
            if not np.array_equal(a == bg, b == bg):
                valid = False
                break
            for obj in objects(a, 4, True):
                values = {int(b[r, c]) for r, c in obj.cells}
                value = {
                    "size": obj.size,
                    "width": obj.right - obj.left + 1,
                    "height": obj.bottom - obj.top + 1,
                    "colors": len(obj.colors),
                }[feature]
                if len(values) != 1:
                    valid = False
                    break
                color = next(iter(values))
                if str(value) in table and table[str(value)] != color:
                    valid = False
                    break
                table[str(value)] = color
        if valid and table:
            result.append(
                Operation("object_rule", (feature, json.dumps(table, sort_keys=True)))
            )
    for py, px in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (3, 3)):
        table = {}
        valid = True
        for a, b in examples:
            for r in range(a.shape[0]):
                for c in range(a.shape[1]):
                    key = f"{r % py},{c % px},{a[r, c]}"
                    if key in table and table[key] != b[r, c]:
                        valid = False
                    table[key] = int(b[r, c])
        if valid:
            result.append(
                Operation("periodic_rule", (py, px, json.dumps(table, sort_keys=True)))
            )
    return result


def primitive_library(examples: Sequence[Example]) -> list[Operation]:
    colors = sorted({int(c) for _, target in examples for c in np.unique(target)})
    inputs = sorted({int(c) for source, _ in examples for c in np.unique(source)})
    operations = [Operation("rotate", (k,)) for k in (1, 2, 3)]
    operations += [Operation("flip", (axis,)) for axis in (0, 1)]
    operations += [
        Operation(name)
        for name in ("transpose", "crop", "strip", "compress", "denoise")
    ]
    operations += [
        Operation("gravity", (direction,))
        for direction in ("up", "down", "left", "right")
    ]
    operations += [
        Operation("symmetry", (direction,))
        for direction in ("horizontal", "vertical", "both", "all")
    ]
    operations += [Operation("complete_rows", (axis,)) for axis in (0, 1)]
    for selector in (
        "largest",
        "smallest",
        "most_colors",
        "top",
        "bottom",
        "left",
        "right",
    ):
        operations.extend(
            Operation("select_object", (selector, connectivity, mono))
            for connectivity, mono in ((4, 0), (4, 1), (8, 0))
        )
    for selector in ("largest", "smallest"):
        operations += [
            Operation(name, (selector, 4, 0))
            for name in ("remove_object", "isolate_object")
        ]
    for color in colors:
        operations.extend(
            Operation(name, (color,))
            for name in (
                "fill_holes",
                "keep_color",
                "crop_color",
                "crop_frame",
                "dilate",
                "fill_rectangles",
                "copy_to_markers",
            )
        )
        operations.extend(
            Operation("replace", (source, color))
            for source in inputs
            if source != color
        )
        operations.extend(
            Operation("connect", (direction, color))
            for direction in ("horizontal", "vertical", "all")
        )
    operations.extend(
        Operation("connect", (direction, "same"))
        for direction in ("horizontal", "vertical", "diagonal", "all")
    )
    operations.extend(
        Operation("extend", (direction, "same"))
        for direction in ("horizontal", "vertical")
    )
    for fy, fx in ((2, 2), (3, 3), (1, 2), (2, 1)):
        operations.extend(
            (
                Operation("upscale", (fy, fx)),
                Operation("tile", (fy, fx)),
                Operation("mirror_tile", (fy, fx, "alternating")),
            )
        )
    operations.extend(
        Operation("downscale", (factor, mode))
        for factor in (2, 3)
        for mode in ("sample", "majority", "foreground")
    )
    operations.extend(
        (Operation("fractal", ("same",)), Operation("scale_mask", ("same",)))
    )
    for axis in (0, 1):
        for count in (2, 3):
            operations.extend(
                Operation("panel", (axis, count, index)) for index in range(count)
            )
            operations.append(
                Operation("combine_panels", (axis, count, "overlay", colors[0]))
            )
            for mode in ("and", "or", "xor", "nor", "difference"):
                operations.extend(
                    Operation("combine_panels", (axis, count, mode, color))
                    for color in colors
                )
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        operations.append(Operation("translate", (dr, dc)))
    target_shapes = {b.shape for _, b in examples}
    if len(target_shapes) == 1:
        h, w = next(iter(target_shapes))
        operations.append(Operation("repeat_pattern", (h, w)))
    return list(dict.fromkeys(operations))


@dataclass(frozen=True)
class Candidate:
    program: Program
    verification: Verification
    source: str
    prior: float = 0.0
    adaptation_score: float = 0.0

    @property
    def rank(self) -> tuple[float, ...]:
        # Never use hidden test labels or an LLM's unverified confidence.
        return (
            float(self.verification.verified),
            self.verification.score,
            self.adaptation_score,
            -float(self.program.complexity),
            self.prior,
        )


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[Candidate, ...]
    expanded: int
    seconds: float
    truncated: bool


class ProgramSynthesisEngine:
    def __init__(
        self,
        executor: ProgramExecutor | None = None,
        max_depth: int = 3,
        beam_width: int = 16,
        max_nodes: int = 3000,
        strategy: Literal["bfs", "dfs"] = "bfs",
    ) -> None:
        if (
            not 1 <= max_depth <= 7
            or min(beam_width, max_nodes) < 1
            or strategy not in ("bfs", "dfs")
        ):
            raise ValueError("Invalid synthesis search limits")
        self.executor = executor if executor is not None else ProgramExecutor()
        self.verifier = ProgramVerifier(self.executor)
        self.max_depth, self.beam_width, self.max_nodes, self.strategy = (
            max_depth,
            beam_width,
            max_nodes,
            strategy,
        )

    def search(
        self,
        examples: Sequence[Example],
        seconds: float = 5.0,
        seeds: Sequence[Candidate] = (),
    ) -> SearchResult:
        if not examples or seconds <= 0:
            raise ValueError("Search requires examples and a positive time budget")
        started = time.perf_counter()
        deadline = started + seconds
        library = primitive_library(examples)
        targets = [target for _, target in examples]
        initial = [source for source, _ in examples]
        identity = Candidate(
            Program(), self.verifier.compare(initial, examples), "pattern"
        )
        best: dict[Program, Candidate] = {identity.program: identity}
        for seed in seeds:
            best[seed.program] = Candidate(
                seed.program,
                self.verifier.verify(seed.program, examples),
                seed.source,
                seed.prior,
            )
        # Learned local rules are useful fallbacks but do not become trusted proofs of transfer.
        for operation in learned_operations(examples):
            program = Program((operation,))
            best[program] = Candidate(
                program, self.verifier.verify(program, examples), "few_shot"
            )
        initial_map = fit_color_map(initial, targets)
        if initial_map is not None:
            mapped = Program((initial_map,))
            best[mapped] = Candidate(
                mapped, self.verifier.verify(mapped, examples), "pattern"
            )
        # Queue gives breadth-first traversal, stack gives genuine depth-first traversal.
        pending: list[tuple[Program, list[Grid], int]] = [(Program(), initial, 0)]
        seen: set[bytes] = set()
        expanded, truncated = 0, False
        while pending:
            prefix, states, depth = pending.pop(0 if self.strategy == "bfs" else -1)
            if depth >= self.max_depth:
                continue
            children: list[tuple[Program, list[Grid], float]] = []
            for operation in library:
                if time.perf_counter() >= deadline or expanded >= self.max_nodes:
                    truncated = True
                    break
                if prefix.steps and prefix.steps[-1] == operation:
                    continue
                expanded += 1
                try:
                    transformed = [
                        self.executor.apply(operation, state) for state in states
                    ]
                except (ValueError, IndexError, TypeError, KeyError, OverflowError):
                    continue
                signature = hashlib.sha256(
                    b"".join(str(a.shape).encode() + a.tobytes() for a in transformed)
                ).digest()
                if signature in seen:
                    continue
                seen.add(signature)
                program = Program(prefix.steps + (operation,))
                verification = self.verifier.compare(transformed, examples)
                best[program] = Candidate(
                    program, verification, "pattern" if depth == 0 else "synthesis"
                )
                fitted = fit_color_map(transformed, targets)
                if fitted is not None and fitted.args != tuple(range(10)):
                    mapped = Program(program.steps + (fitted,))
                    best[mapped] = Candidate(
                        mapped, self.verifier.verify(mapped, examples), "synthesis"
                    )
                children.append((program, transformed, verification.score))
            children.sort(key=lambda item: -item[2])
            chosen_children = children[: self.beam_width]
            if self.strategy == "dfs":
                chosen_children.reverse()
            pending.extend(
                (program, states, depth + 1) for program, states, _ in chosen_children
            )
            if truncated or any(
                candidate.verification.verified and _is_structural(candidate.program)
                for candidate in best.values()
            ):
                break
        candidates = tuple(
            sorted(best.values(), key=lambda c: c.rank, reverse=True)[:32]
        )
        return SearchResult(
            candidates, expanded, time.perf_counter() - started, truncated
        )


def task_features(examples: Sequence[Example]) -> tuple[float, ...]:
    if not examples:
        raise ValueError("Task features require demonstrations")
    vectors = []
    for a, b in examples:
        vectors.append(
            (
                a.shape[0] / 30,
                a.shape[1] / 30,
                b.shape[0] / 30,
                b.shape[1] / 30,
                len(np.unique(a)) / 10,
                len(np.unique(b)) / 10,
                float(np.mean(a != background(a))),
                float(np.mean(b != background(b))),
                min(len(objects(a)), 30) / 30,
                min(len(objects(b)), 30) / 30,
            )
        )
    return tuple(float(value) for value in np.asarray(vectors).mean(axis=0))


@dataclass(frozen=True)
class PatternRecord:
    source_id: str
    features: tuple[float, ...]
    program: Program


class MetaLearningModule:
    """Verified demonstration programs from training tasks, with few-shot rebinding."""

    def __init__(self, executor: ProgramExecutor, capacity: int = 128) -> None:
        if capacity < 1:
            raise ValueError("Memory capacity must be positive")
        self.executor, self.capacity = executor, capacity
        self.verifier = ProgramVerifier(executor)
        self.patterns: list[PatternRecord] = []

    def store(
        self,
        source_id: str,
        examples: Sequence[Example],
        program: Program,
        source_split: str,
    ) -> bool:
        if source_split != "training":
            raise ValueError(
                "Evaluation-task programs cannot enter the cross-task training memory"
            )
        if not self.verifier.verify(program, examples).verified:
            return False
        if any(step.op in ("local_rule", "periodic_rule") for step in program.steps):
            return False
        record = PatternRecord(source_id, task_features(examples), program)
        if record not in self.patterns:
            self.patterns.append(record)
            self.patterns = self.patterns[-self.capacity :]
        return True

    def retrieve(
        self,
        examples: Sequence[Example],
        exclude_ids: set[str] | None = None,
        top_k: int = 8,
    ) -> list[Candidate]:
        exclude = set() if exclude_ids is None else exclude_ids
        feature = np.asarray(task_features(examples))
        scored = sorted(
            (
                (float(np.linalg.norm(feature - np.asarray(record.features))), record)
                for record in self.patterns
                if record.source_id not in exclude
            ),
            key=lambda item: item[0],
        )
        result = []
        for distance, record in scored[:top_k]:
            for adapted in self.adapt(record.program, examples[:3]):
                result.append(
                    Candidate(
                        adapted,
                        self.verifier.verify(adapted, examples),
                        "meta_transfer",
                        1 / (1 + distance),
                    )
                )
        return result

    def adapt(self, program: Program, examples: Sequence[Example]) -> list[Program]:
        result = [program]
        # Refit a color binding to 2-3 new examples; never carry a previous task's
        # concrete color mapping as evidence that it applies to the new task.
        structural = Program(
            tuple(step for step in program.steps if step.op != "map_colors")
        )
        try:
            predictions = [self.executor.execute(structural, a) for a, _ in examples]
        except (ValueError, IndexError, TypeError, KeyError, OverflowError):
            return result
        fitted = fit_color_map(predictions, [b for _, b in examples])
        if fitted is not None and len(structural.steps) < 8:
            result.append(Program(structural.steps + (fitted,)))
        return list(dict.fromkeys(result))

    def adaptation_score(self, program: Program, examples: Sequence[Example]) -> float:
        if len(examples) < 2:
            return 0.0
        successes = 0
        for held in range(min(3, len(examples))):
            fit = [pair for index, pair in enumerate(examples) if index != held][:3]
            if any(
                step.op
                in (
                    "local_rule",
                    "periodic_rule",
                    "object_rule",
                    "region_classifier",
                    "tile_transforms",
                )
                for step in program.steps
            ):
                alternatives = [
                    Program((operation,))
                    for operation in learned_operations(fit)
                    if len(program.steps) == 1 and operation.op == program.steps[0].op
                ]
            else:
                # A task-adapted color map must be learned afresh in each fold.
                structural = Program(
                    tuple(step for step in program.steps if step.op != "map_colors")
                )
                alternatives = (
                    self.adapt(structural, fit) if structural != program else [program]
                )
            succeeds = any(
                self.verifier.verify(candidate, fit).verified
                and self.verifier.verify(candidate, [examples[held]]).verified
                for candidate in alternatives
            )
            successes += int(succeeds)
        return successes / min(3, len(examples))

    def save(self, path: Path) -> None:
        payload = {
            "schema": 1,
            "source_split": "training",
            "patterns": [
                {
                    "source_id": item.source_id,
                    "features": list(item.features),
                    "program": item.program.encode(),
                }
                for item in self.patterns
            ],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)

    def load(self, path: Path) -> None:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(value, dict)
            or value.get("schema") != 1
            or value.get("source_split") != "training"
        ):
            raise ValueError("Untrusted or incompatible meta-learning memory")
        patterns = value.get("patterns")
        if not isinstance(patterns, list) or len(patterns) > self.capacity:
            raise ValueError("Invalid memory size")
        loaded = []
        for item in patterns:
            if not isinstance(item, dict) or not isinstance(item.get("source_id"), str):
                raise ValueError("Invalid memory record")
            features = item.get("features")
            if (
                not isinstance(features, list)
                or len(features) != 10
                or any(
                    type(x) not in (int, float) or not math.isfinite(x)
                    for x in features
                )
            ):
                raise ValueError("Invalid memory features")
            loaded.append(
                PatternRecord(
                    item["source_id"],
                    tuple(float(x) for x in features),
                    parse_program(item.get("program")),
                )
            )
        self.patterns = loaded


class JSONLanguageModel(Protocol):
    def generate_json(self, prompt: str) -> dict[str, object]: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen3.5:4b",
        base_url: str = "http://localhost:11434",
        timeout: float = 90.0,
        context_length: int = 16384,
    ) -> None:
        if timeout <= 0 or not 2048 <= context_length <= 32768:
            raise ValueError("Invalid LLM resource limits")
        self.model, self.base_url, self.timeout, self.context_length = (
            model,
            base_url.rstrip("/"),
            timeout,
            context_length,
        )
        self.call_count, self.seconds = 0, 0.0
        self.errors: list[str] = []
        self.owned_load = False

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/api/tags", timeout=5
            ) as response:
                tags = json.load(response)
            return any(
                item.get("name") == self.model or item.get("model") == self.model
                for item in tags.get("models", [])
            )
        except (OSError, ValueError) as error:
            self.errors.append(str(error))
            return False

    def mark_load_ownership(self) -> None:
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/api/ps", timeout=5
            ) as response:
                running = json.load(response)
            self.owned_load = not any(
                item.get("name") == self.model or item.get("model") == self.model
                for item in running.get("models", [])
            )
        except (OSError, ValueError):
            self.owned_load = False

    def generate_json(self, prompt: str) -> dict[str, object]:
        if len(prompt) > 90_000:
            raise ValueError("Hypothesis prompt exceeds bounded context")
        operation_schema = {
            "type": "object",
            "required": ["op", "args"],
            "properties": {
                "op": {"type": "string", "enum": list(ARITIES)},
                "args": {
                    "type": "array",
                    "maxItems": 10,
                    "items": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                },
            },
        }
        schema: dict[str, object] = {
            "type": "object",
            "required": ["hypothesis", "programs"],
            "properties": {
                "hypothesis": {"type": "string"},
                "programs": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "array",
                        "maxItems": 8,
                        "items": operation_schema,
                    },
                },
            },
        }
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.2,
                "seed": 42,
                "num_ctx": self.context_length,
                "num_predict": 1600,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        self.call_count += 1
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                envelope = json.load(response)
            if "error" in envelope:
                raise ValueError(str(envelope["error"]))
            content = json.loads(envelope.get("response", ""))
            if not isinstance(content, dict):
                raise ValueError("LLM response must be a JSON object")
            return cast(dict[str, object], content)
        except (OSError, ValueError) as error:
            self.errors.append(f"{type(error).__name__}: {error}")
            raise
        finally:
            self.seconds += time.perf_counter() - started

    def unload_owned(self) -> None:
        if not self.owned_load or not self.call_count:
            return
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            json.dumps({"model": self.model, "keep_alive": 0}).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                response.read()
        except OSError as error:
            self.errors.append(f"Model unload failed: {error}")


DSL_GUIDE = """A program is a sequence of JSON objects {"op":name,"args":[...]}; each transforms the previous grid.
No Python, no task IDs, no literal answer grids. Colors 0..9; bg means most common input color.
rotate:[quarter_turns_ccw]; flip:[0 vertical or 1 horizontal]; transpose:[]; crop:[bg or color] (bbox excluding color);
crop_color:[color] (bbox of color); strip:[] (remove empty rows/columns); compress:[] (deduplicate adjacent lines);
upscale:[rows_factor,cols_factor]; tile:[row_copies,col_copies]; mirror_tile:[rows,cols,"alternating"|"horizontal"|"vertical"];
downscale:[factor,"sample"|"majority"|"foreground"]; replace:[source_color or "bg",target_color]; map_colors:[10 target colors for 0..9];
keep_color:[color]; select_object:["largest"|"smallest"|"top"|"bottom"|"left"|"right"|"most_colors"|"widest"|"tallest",4 or 8 connectivity,0 multicolor or 1 monochrome];
remove_object/isolate_object: same arguments; fill_holes:[paint_color]; connect:["horizontal"|"vertical"|"diagonal"|"all",paint_color or "same"];
extend:["horizontal"|"vertical",paint_color or "same"]; gravity:["up"|"down"|"left"|"right"] (pack cells);
symmetry:["horizontal"|"vertical"|"both"|"diagonal"|"all"] (fill missing reflected cells);
outline:[color]; dilate:[paint_color]; denoise:[]; translate:[delta_row,delta_col];
panel:[axis 0 rows/1 cols,panel_count,index]; combine_panels:[axis,count,"and"|"or"|"xor"|"nor"|"difference"|"overlay",paint_color];
count:["objects" or "cells",paint_color] (1-row tally); sort_rows:[axis]; sort_objects:["horizontal"|"vertical",gap];
draw_boxes:[paint_color,"outline"|"filled"]; fill_rectangles:[paint_color]; repeat_pattern:[output_height,output_width];
fractal:["same"] (replace each foreground pixel by whole input); scale_mask:["same" or paint_color];
crop_frame:[frame_color]; recolor_size:[size_threshold,small_color,large_color]; complete_rows:[axis]; copy_to_markers:[marker_color].
Return {"hypothesis":"natural-language explanation","programs":[[operations],[alternative operations]]}.
Prefer a short structural rule that generalizes to different shapes/colors, not memorized examples.
"""


@dataclass(frozen=True)
class Hypothesis:
    description: str
    programs: tuple[Program, ...]
    errors: tuple[str, ...]


class LLMHypothesisGenerator:
    def __init__(self, llm: JSONLanguageModel) -> None:
        self.llm = llm

    def generate(
        self,
        examples: Sequence[Example],
        feedback: Sequence[str] = (),
        previous: str = "",
    ) -> Hypothesis:
        demonstrations = [
            {"input": a.tolist(), "output": b.tolist()} for a, b in examples[:3]
        ]
        prompt = (
            "Infer the ARC transformation from demonstrations. Generate up to three different programs.\n"
            + DSL_GUIDE
            + "\nDemonstrations: "
            + json.dumps(demonstrations, separators=(",", ":"))
        )
        if feedback:
            prompt += (
                "\nPrevious hypothesis: "
                + previous
                + "\nSymbolic execution failed:\n"
                + "\n".join(feedback)[:6000]
                + "\nCorrect the programs."
            )
        response = self.llm.generate_json(prompt)
        description, raw = response.get("hypothesis", ""), response.get("programs", [])
        if (
            not isinstance(description, str)
            or not isinstance(raw, list)
            or len(raw) > 3
        ):
            raise ValueError("Invalid hypothesis response")
        programs, errors = [], []
        for candidate in raw:
            try:
                programs.append(parse_program(candidate))
            except ValueError as error:
                errors.append(str(error))
        return Hypothesis(description, tuple(programs), tuple(errors))


class NeSTRProgramVerifier:
    def __init__(
        self,
        generator: LLMHypothesisGenerator,
        verifier: ProgramVerifier,
        correction_rounds: int = 1,
    ) -> None:
        if not 0 <= correction_rounds <= 3:
            raise ValueError("Correction budget must be 0..3")
        self.generator, self.verifier, self.correction_rounds = (
            generator,
            verifier,
            correction_rounds,
        )
        self.log: list[dict[str, object]] = []

    def propose(self, examples: Sequence[Example]) -> list[Candidate]:
        candidates: list[Candidate] = []
        feedback: list[str] = []
        previous = ""
        self.log = []
        for attempt in range(self.correction_rounds + 1):
            try:
                hypothesis = self.generator.generate(examples, feedback, previous)
            except (OSError, ValueError) as error:
                self.log.append(
                    {"attempt": attempt, "error": f"{type(error).__name__}: {error}"}
                )
                break
            previous, feedback = hypothesis.description, list(hypothesis.errors)
            if hypothesis.errors:
                self.log.append(
                    {
                        "attempt": attempt,
                        "status": "PARSE_REJECTED",
                        "hypothesis": hypothesis.description,
                        "errors": list(hypothesis.errors),
                    }
                )
            for program in hypothesis.programs:
                verification = self.verifier.verify(program, examples)
                candidates.append(
                    Candidate(
                        program,
                        verification,
                        "llm" if attempt == 0 else "llm_correction",
                    )
                )
                if not verification.verified:
                    feedback.extend(
                        [json.dumps(program.encode())] + list(verification.errors)
                    )
                self.log.append(
                    {
                        "attempt": attempt,
                        "hypothesis": hypothesis.description,
                        "program": program.encode(),
                        "status": "TRAIN_VERIFIED"
                        if verification.verified
                        else "REJECTED",
                        "training_exact": verification.exact,
                        "training_total": verification.total,
                        "feedback": list(verification.errors),
                    }
                )
            if any(c.verification.verified for c in candidates):
                break
            if not feedback:
                feedback = [
                    "No executable programs returned; choose operations from the DSL."
                ]
        return candidates


@dataclass(frozen=True)
class ImaginedScenario:
    actions: tuple[int, ...]
    predicted_reward: float
    final_state: tuple[float, ...]


class WorldModelImagination(nn.Module):
    def __init__(self, world_model: WorldModel) -> None:
        super().__init__()
        self.world_model = world_model
        self.reward_head = nn.Sequential(
            nn.Linear(world_model.state_dim * 2 + world_model.action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        ).to(world_model.device)
        self.reward_optimizer = torch.optim.Adam(self.reward_head.parameters(), lr=1e-3)

    def fit(
        self,
        states: Tensor,
        actions: Tensor,
        next_states: Tensor,
        rewards: Tensor,
        epochs: int = 16,
    ) -> dict[str, float]:
        if epochs < 1 or states.ndim != 2 or next_states.shape != states.shape:
            raise ValueError("Invalid imagination training batch")
        device = self.world_model.device
        states, actions = states.to(device), actions.to(device)
        next_states, rewards = next_states.to(device), rewards.to(device)
        inputs = torch.cat(
            (
                states,
                next_states,
                F.one_hot(actions.long(), self.world_model.action_dim).float(),
            ),
            dim=1,
        )
        world_metrics: dict[str, float] = {}
        for _ in range(epochs):
            world_metrics = self.world_model.train_step(states, actions, next_states)
            self.reward_optimizer.zero_grad(set_to_none=True)
            predicted = cast(Tensor, self.reward_head(inputs)).squeeze(1)
            reward_loss = F.mse_loss(predicted, rewards)
            reward_loss.backward()  # type: ignore[no-untyped-call]
            self.reward_optimizer.step()
        return {
            "state_loss": world_metrics["state_loss"],
            "reward_loss": float(reward_loss.detach().item()),
            "training_transitions": float(states.shape[0]),
        }

    @torch.no_grad()
    def imagine(
        self,
        state: Tensor,
        horizon: int = 3,
        beam_width: int = 4,
        discount: float = 0.95,
    ) -> list[ImaginedScenario]:
        if not 1 <= horizon <= 6 or not 1 <= beam_width <= 32 or not 0 <= discount <= 1:
            raise ValueError("Invalid imagination budget")
        model = self.world_model
        if state.shape != (model.state_dim,) or not bool(torch.isfinite(state).all()):
            raise ValueError("Invalid initial world state")
        states = state.to(model.device)[None]
        scores = torch.zeros(1, device=model.device)
        paths: list[tuple[int, ...]] = [()]
        for depth in range(horizon):
            count = states.shape[0]
            actions = torch.arange(model.action_dim, device=model.device).repeat(count)
            branches = states.repeat_interleave(model.action_dim, dim=0)
            predicted, _, _ = model.forward(branches, actions)
            reward_inputs = torch.cat(
                (branches, predicted, F.one_hot(actions, model.action_dim).float()),
                dim=1,
            )
            rewards = cast(Tensor, self.reward_head(reward_inputs)).squeeze(1)
            combined = (
                scores.repeat_interleave(model.action_dim) + rewards * discount**depth
            )
            values, indices = combined.topk(min(beam_width, combined.numel()))
            choices = indices.cpu().tolist()
            paths = [
                paths[index // model.action_dim] + (index % model.action_dim,)
                for index in choices
            ]
            states, scores = predicted[indices], values
        return [
            ImaginedScenario(path, float(score), tuple(float(x) for x in final))
            for path, score, final in zip(
                paths, scores.cpu().tolist(), states.cpu().tolist()
            )
        ]


def _is_structural(program: Program) -> bool:
    return not any(
        step.op in ("local_rule", "periodic_rule", "object_rule", "region_classifier")
        for step in program.steps
    )


@dataclass(frozen=True)
class SolveResult:
    predictions: tuple[Grid, ...]
    chosen: Candidate
    candidates: tuple[Candidate, ...]
    seconds: float
    search_nodes: int
    search_truncated: bool
    llm_log: tuple[dict[str, object], ...]


class EnhancedARCSolver:
    def __init__(
        self,
        agi: ScalableAGI | None = None,
        llm_client: JSONLanguageModel | None = None,
        engine: ProgramSynthesisEngine | None = None,
        meta: MetaLearningModule | None = None,
        search_seconds: float = 5.0,
        correction_rounds: int = 1,
    ) -> None:
        if search_seconds <= 0:
            raise ValueError("Search time budget must be positive")
        self.agi = agi
        self.engine = engine if engine is not None else ProgramSynthesisEngine()
        self.meta = (
            meta if meta is not None else MetaLearningModule(self.engine.executor)
        )
        self.search_seconds = search_seconds
        self.nestr = (
            None
            if llm_client is None
            else NeSTRProgramVerifier(
                LLMHypothesisGenerator(llm_client),
                self.engine.verifier,
                correction_rounds,
            )
        )
        self.last_result: SolveResult | None = None

    def solve(
        self,
        examples: Sequence[Example],
        test_inputs: Sequence[Grid],
        task_id: str = "",
    ) -> SolveResult:
        if not examples or not test_inputs:
            raise ValueError("Need demonstrations and test inputs")
        # This API deliberately has no test-output argument.
        demonstrations = [(grid(a), grid(b)) for a, b in examples]
        inputs = [grid(a) for a in test_inputs]
        started = time.perf_counter()
        if self.agi is not None:
            sample = inputs[0]
            features = np.concatenate(
                (
                    np.bincount(sample.ravel(), minlength=10) / sample.size,
                    np.asarray(sample.shape) / 30,
                )
            )
            ids = self.agi.expert_to_global[0][: len(features)]
            self.agi.reset_state()
            self.agi.step(ids, features[: len(ids)].tolist())
        seeds = self.meta.retrieve(demonstrations, {task_id})
        searched = self.engine.search(demonstrations, self.search_seconds, seeds)
        candidates = list(searched.candidates)
        llm_log: tuple[dict[str, object], ...] = ()
        if self.nestr is not None and not any(
            c.verification.verified and _is_structural(c.program) for c in candidates
        ):
            candidates.extend(self.nestr.propose(demonstrations))
            llm_log = tuple(self.nestr.log)
        unique: dict[Program, Candidate] = {}
        for candidate in candidates:
            previous = unique.get(candidate.program)
            if previous is None or candidate.rank > previous.rank:
                unique[candidate.program] = candidate
        ranked = sorted(unique.values(), key=lambda c: c.rank, reverse=True)
        adapted = [
            Candidate(
                c.program,
                c.verification,
                c.source,
                c.prior,
                self.meta.adaptation_score(c.program, demonstrations),
            )
            for c in ranked[:16]
        ]
        adapted.sort(key=lambda c: c.rank, reverse=True)
        for candidate in adapted:
            try:
                predictions = tuple(
                    self.engine.executor.execute(candidate.program, value)
                    for value in inputs
                )
            except (ValueError, IndexError, TypeError, KeyError, OverflowError):
                continue
            result = SolveResult(
                predictions,
                candidate,
                tuple(adapted),
                time.perf_counter() - started,
                searched.expanded,
                searched.truncated,
                llm_log,
            )
            self.last_result = result
            return result
        identity = Program()
        fallback = Candidate(
            identity,
            self.engine.verifier.verify(identity, demonstrations),
            "identity_fallback",
        )
        result = SolveResult(
            tuple(value.copy() for value in inputs),
            fallback,
            tuple(adapted),
            time.perf_counter() - started,
            searched.expanded,
            searched.truncated,
            llm_log,
        )
        self.last_result = result
        return result

    def solve_task(
        self,
        examples: Sequence[tuple[npt.ArrayLike, npt.ArrayLike]],
        test_input: npt.ArrayLike,
    ) -> Grid:
        return self.solve(
            [(grid(a), grid(b)) for a, b in examples], [grid(test_input)]
        ).predictions[0]

    def evaluate(
        self,
        tasks: Sequence[v9.ARCTask],
        progress: Callable[[dict[str, object]], None] | None = None,
    ) -> dict[str, object]:
        correct, test_correct, test_total = 0, 0, 0
        records: list[dict[str, object]] = []
        memory_before = tuple(self.meta.patterns)
        started = time.perf_counter()
        for index, task in enumerate(tasks):
            task_id = task.get("id", f"task_{index}")
            if not task["test"]:
                raise ValueError("Task has no test inputs")
            if progress is not None:
                progress(
                    {
                        "phase": "solving",
                        "task_id": task_id,
                        "index": index + 1,
                        "total": len(tasks),
                    }
                )
            examples = [
                (grid(pair["input"]), grid(pair["output"])) for pair in task["train"]
            ]
            inputs = [grid(pair["input"]) for pair in task["test"]]
            # Predictions are finalized before the evaluator reads any held-out answer.
            solved = self.solve(examples, inputs, task_id)
            expected = [grid(pair["output"]) for pair in task["test"]]
            outcomes = [
                bool(np.array_equal(prediction, answer))
                for prediction, answer in zip(solved.predictions, expected)
            ]
            correct += int(all(outcomes))
            test_correct += sum(outcomes)
            test_total += len(outcomes)
            chosen = solved.chosen
            record: dict[str, object] = {
                "task_id": task_id,
                "correct": all(outcomes),
                "test_correct": outcomes,
                "seconds": solved.seconds,
                "source": chosen.source,
                "program": chosen.program.encode(),
                "training_exact": chosen.verification.exact,
                "training_total": chosen.verification.total,
                "training_pixel_accuracy": chosen.verification.pixel_accuracy,
                "few_shot_cross_validation": chosen.adaptation_score,
                "search_nodes": solved.search_nodes,
                "search_truncated": solved.search_truncated,
                "llm_log": list(solved.llm_log),
                "predictions": [p.tolist() for p in solved.predictions],
            }
            records.append(record)
            if progress is not None:
                progress(
                    {
                        "phase": "scored",
                        "task_id": task_id,
                        "correct": all(outcomes),
                        "seconds": solved.seconds,
                        "source": chosen.source,
                    }
                )
        if tuple(self.meta.patterns) != memory_before:
            raise RuntimeError("Cross-task memory changed during evaluation")
        accuracy = correct / max(1, len(tasks))
        return {
            "total": len(tasks),
            "correct": correct,
            "accuracy": accuracy,
            "target_accuracy": 0.6,
            "target_met": accuracy >= 0.6,
            "test_total": test_total,
            "test_correct": test_correct,
            "seconds": time.perf_counter() - started,
            "tasks": records,
            "selection": "first sorted official task IDs, same regression subset as v9",
            "memory_frozen_during_evaluation": True,
        }


ARCTaskSolver = EnhancedARCSolver


def _examples(task: v9.ARCTask) -> list[Example]:
    return [(grid(pair["input"]), grid(pair["output"])) for pair in task["train"]]


def sampled_gpu_memory_mb(index: int = 0) -> float | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        return float(completed.stdout.strip()) * 1.048576
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run_demo() -> tuple[EnhancedARCSolver, dict[str, object]]:
    parser = argparse.ArgumentParser(
        description="CMN-SR v10: demonstration-verified program synthesis"
    )
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument(
        "--split", choices=("training", "evaluation"), default="evaluation"
    )
    parser.add_argument("--arc-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=Path.cwd() / ".arc_agi_cache")
    parser.add_argument("--meta-tasks", type=int, default=100)
    parser.add_argument(
        "--memory", type=Path, default=Path.cwd() / "cmn_sr_v10_memory.json"
    )
    parser.add_argument("--search-seconds", type=float, default=5.0)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--llm-model", default="qwen3.5:4b")
    parser.add_argument("--llm-timeout", type=float, default=90.0)
    parser.add_argument("--llm-context", type=int, default=16384)
    parser.add_argument("--corrections", type=int, default=1)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--device", default=str(DEVICE))
    parser.add_argument(
        "--report", type=Path, default=Path.cwd() / "cmn_sr_v10_results.json"
    )
    parser.add_argument("--require-target", action="store_true")
    args = parser.parse_args()
    if args.tasks < 10 or not 0 <= args.meta_tasks <= 400:
        parser.error("At least 10 evaluation tasks required; meta-tasks must be 0..400")
    device = torch.device(args.device)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    agi = ScalableAGI(device=device)
    engine = ProgramSynthesisEngine(
        max_depth=args.max_depth, beam_width=args.beam_width
    )
    meta = MetaLearningModule(engine.executor)
    tasks = v9.load_arc_tasks(args.cache, args.tasks, args.split, args.arc_dir)
    evaluation_ids = {task.get("id", "") for task in tasks}
    if args.memory.exists():
        meta.load(args.memory)
        meta.patterns = [
            item for item in meta.patterns if item.source_id not in evaluation_ids
        ]
    meta_started = time.perf_counter()
    if args.meta_tasks:
        training = v9.load_arc_tasks(args.cache, args.meta_tasks, "training")
        quick = ProgramSynthesisEngine(
            engine.executor, max_depth=1, beam_width=4, max_nodes=600
        )
        for task in training:
            task_id = task.get("id", "")
            if task_id in evaluation_ids:
                continue
            demonstrations = _examples(task)
            searched = quick.search(demonstrations, seconds=0.4)
            for candidate in searched.candidates[:4]:
                if candidate.verification.verified:
                    meta.store(task_id, demonstrations, candidate.program, "training")
        meta.save(args.memory)
    meta_seconds = time.perf_counter() - meta_started
    print(
        json.dumps(
            {
                "phase": "meta_learning",
                "patterns": len(meta.patterns),
                "seconds": meta_seconds,
            }
        ),
        flush=True,
    )
    # Learn transitions from actual environment experience, then plan in latent imagination.
    env = v9.GridWorldEnv(seed=91)
    state = env.reset()
    transitions = []
    for step in range(32):
        action = step % env.n_actions
        next_state, reward, done = env.step(action)
        transitions.append((state.copy(), action, next_state.copy(), reward))
        state = env.reset() if done else next_state
    world = WorldModel(len(state), env.n_actions, latent_dim=32, device=device)
    imagination = WorldModelImagination(world)
    imagination_loss = imagination.fit(
        torch.as_tensor(np.stack([t[0] for t in transitions]), device=device),
        torch.tensor([t[1] for t in transitions], device=device),
        torch.as_tensor(np.stack([t[2] for t in transitions]), device=device),
        torch.tensor([t[3] for t in transitions], dtype=torch.float32, device=device),
    )
    scenarios = imagination.imagine(torch.as_tensor(state, device=device))
    llm = (
        None
        if args.no_llm
        else OllamaLLM(
            args.llm_model, timeout=args.llm_timeout, context_length=args.llm_context
        )
    )
    if llm is not None and not llm.available():
        raise RuntimeError(
            f"Requested local LLM is unavailable: {args.llm_model}; use --no-llm for an explicit ablation"
        )
    if llm is not None:
        llm.mark_load_ownership()
    solver = EnhancedARCSolver(
        agi, llm, engine, meta, args.search_seconds, args.corrections
    )
    gpu_samples: list[float] = []

    def progress(message: dict[str, object]) -> None:
        sample = (
            sampled_gpu_memory_mb(agi.device.index or 0)
            if agi.device.type == "cuda"
            else None
        )
        if sample is not None:
            gpu_samples.append(sample)
            message["total_device_used_mb"] = sample
        print(json.dumps(message), flush=True)

    try:
        evaluated = solver.evaluate(tasks, progress)
    finally:
        if llm is not None:
            llm.unload_owned()
    agi.memory_manager.synchronize()
    report: dict[str, object] = {
        "version": 10,
        "python": sys.version,
        "torch": torch.__version__,
        "device": str(agi.device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arc_revision": v9.ARC_REVISION if args.arc_dir is None else "local-unverified",
        "arc_split": args.split,
        "evaluation": evaluated,
        "meta_patterns": len(meta.patterns),
        "meta_seconds": meta_seconds,
        "meta_source_split": "training",
        "search_compute": "CPU numpy (bounded grids)",
        "llm": {
            "enabled": llm is not None,
            "model": None if llm is None else llm.model,
            "calls": 0 if llm is None else llm.call_count,
            "seconds": 0 if llm is None else llm.seconds,
            "errors": [] if llm is None else llm.errors,
        },
        "imagination": {
            "device": str(world.device),
            "training": imagination_loss,
            "scenarios": [
                {
                    "actions": list(s.actions),
                    "predicted_reward": s.predicted_reward,
                    "final_state": list(s.final_state),
                }
                for s in scenarios
            ],
            "note": "Predicted rewards from a small learned model; no planning-success claim.",
        },
        "pytorch_memory": agi.memory_manager.get_memory_stats(),
        "sampled_total_device_peak_mb": max(gpu_samples) if gpu_samples else None,
        "memory_note": "PyTorch allocator statistics exclude Ollama's separate process.",
        "accuracy_note": "All test grids in a task must match exactly. No test outputs enter solve(). 60% is an empirical target, not guaranteed.",
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": "complete",
                "accuracy": evaluated["accuracy"],
                "correct": evaluated["correct"],
                "total": evaluated["total"],
                "target_met": evaluated["target_met"],
                "seconds": evaluated["seconds"],
                "report": str(args.report),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.require_target and not evaluated["target_met"]:
        raise SystemExit(2)
    return solver, report


if __name__ == "__main__":
    run_demo()
