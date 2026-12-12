# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

"""SVG rendering and pluggable formatter registry for kauri algebraic objects."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .core.basis import (
    Tensor,
    _AlgebraElement,
    _BasisElement,
    _ForestBase,
    _TreeBase,
)
from .core.linear import LinearCombination

# ── Configuration constants ──────────────────────────────────────────────
NODE_RADIUS = 4
EDGE_WIDTH = 1.5
LEVEL_SPACING = 20
SIBLING_GAP = 10
TREE_GAP = 5
TERM_GAP = 18
COEFF_GAP = 6
TENSOR_GAP = 14
DISPLAY_GAP = 20
FONT_SIZE = 14
PADDING = 8
CHAR_WIDTH_FACTOR = 0.6
NODE_STROKE_WIDTH = 1.0

COLORS = [
    "black",
    "firebrick",
    "mediumblue",
    "forestgreen",
    "rebeccapurple",
    "darkorange",
    "grey",
    "dodgerblue",
    "deeppink",
]

# Pluggable formatter registry for future output formats (Butcher, LaTeX, ASCII, ...)
_FORMATTERS: dict[str, Callable[..., str]] = {}


def register_formatter(name: str, fn: Callable[..., str]) -> None:
    """Register a custom output formatter callable under *name*."""
    if not callable(fn):
        raise TypeError(f"Formatter must be callable, got {type(fn).__name__}.")
    _FORMATTERS[name] = fn


def format_expr(obj: Any, fmt: str = "svg", **kwargs: Any) -> str:
    """Format an algebraic object using a registered formatter (default ``'svg'``)."""
    if fmt == "svg":
        return to_svg(obj, **kwargs)
    fn = _FORMATTERS.get(fmt)
    if fn is None:
        available = sorted(["svg", *_FORMATTERS.keys()])
        raise ValueError(f"Unknown format {fmt!r}. Available formats: {available}.")
    return fn(obj, **kwargs)


# ── Helpers ──────────────────────────────────────────────────────────────


def _coeff_str(c: Any, rationalise: bool = False, tol: float = 1e-10) -> str:
    if rationalise:
        import sympy as sp

        return str(sp.nsimplify(c, tolerance=tol, rational=True))
    return str(c)


def _shift_items_x(items: list[tuple], offset: float) -> list[tuple]:
    shifted: list[tuple] = []
    for item in items:
        kind = item[0]
        if kind == "node":
            shifted.append(("node", item[1] + offset, item[2], item[3]))
        elif kind == "edge":
            shifted.append(("edge", item[1] + offset, item[2], item[3] + offset, item[4]))
        elif kind == "text":
            shifted.append(("text", item[1] + offset, item[2], item[3], item[4]))
        else:
            raise ValueError(f"Unknown render item kind: {kind!r}")
    return shifted


def _color_index(color: Any) -> int:
    if type(color) is int:
        return color
    return (abs(hash(color)) % (len(COLORS) - 1)) + 1


# ── Layer 1: Direct Structural Layout ────────────────────────────────────


def _layout_tree(tree: _TreeBase, x_center: float, y_base: float, scale: float):
    """Lay out a single non-empty tree directly from ``_children`` and ``_color``."""
    gap = SIBLING_GAP * scale
    level_sp = LEVEL_SPACING * scale
    children = tree._children

    if not children:
        return [("node", x_center, y_base, _color_index(tree._color))], gap, level_sp

    items: list[tuple] = []
    branch_items = []
    branch_widths = []
    branch_heights = []
    for ch in children:
        b_items, b_w, b_h = _layout_tree(ch, 0.0, y_base + level_sp, scale)
        branch_items.append(b_items)
        branch_widths.append(b_w)
        branch_heights.append(b_h)

    total_width = max(sum(branch_widths) + (len(branch_widths) - 1) * gap, gap)
    pos = x_center - total_width / 2
    for b_items, b_w in zip(branch_items, branch_widths):
        offset_x = pos + b_w / 2
        items.extend(_shift_items_x(b_items, offset_x))
        items.append(("edge", x_center, y_base, offset_x, y_base + level_sp))
        pos += b_w + gap

    items.append(("node", x_center, y_base, _color_index(tree._color)))
    max_height = max(branch_heights) + level_sp
    return items, total_width, max_height


def _layout_basis(basis: _BasisElement, x_start: float, y_base: float, scale: float):
    """Lay out any basis element (Tree, PlanarTree, Forest, OrderedForest, n-fold Tensor)."""
    fs = FONT_SIZE * scale
    cw = CHAR_WIDTH_FACTOR
    gap = TREE_GAP * scale

    if isinstance(basis, Tensor):
        tensor_gap = TENSOR_GAP * scale
        items: list[tuple] = []
        x = x_start
        max_h = 0.0
        for idx, factor in enumerate(basis._factors):
            if idx > 0:
                x += tensor_gap / 2
                items.append(("text", x + fs * cw / 2, y_base, "\u2297", fs))
                x += fs * cw + tensor_gap / 2
            f_items, f_w, f_h = _layout_basis(factor, x, y_base, scale)
            items.extend(f_items)
            x += f_w
            max_h = max(max_h, f_h)
        return items, x - x_start, max(max_h, LEVEL_SPACING * scale)

    if isinstance(basis, _TreeBase):
        t_items, t_w, t_h = _layout_tree(basis, 0.0, y_base, scale)
        return _shift_items_x(t_items, x_start + t_w / 2), t_w, t_h

    if isinstance(basis, _ForestBase):
        trees = basis._trees
        if not trees:
            return (
                [("text", x_start + fs * cw / 2, y_base, "\u2205", fs)],
                fs * cw,
                LEVEL_SPACING * scale,
            )
        items = []
        x = x_start
        max_h = 0.0
        for tr in trees:
            t_items, t_w, t_h = _layout_tree(tr, 0.0, y_base, scale)
            items.extend(_shift_items_x(t_items, x + t_w / 2))
            x += t_w + gap
            max_h = max(max_h, t_h)
        width = max(x - x_start - gap, 0.0)
        return items, width, max(max_h, LEVEL_SPACING * scale)

    # Custom _BasisElement fallback: render repr
    text = repr(basis)
    w = len(text) * fs * cw
    return [("text", x_start + w / 2, y_base, text, fs)], w, LEVEL_SPACING * scale


def _format_coeff(c: Any, is_first: bool, rationalise: bool) -> str:
    try:
        abs_c = abs(c)
        is_neg = bool(c < 0)
    except TypeError:
        return _coeff_str(c, rationalise)
    if abs_c == 1:
        if is_first:
            return "" if not is_neg else "\u2212"
        return ""
    s = _coeff_str(abs_c, rationalise)
    if is_first and is_neg:
        return "\u2212" + s
    return s


def _layout_coeff_op(
    items: list[tuple], x: float, c: Any, is_first: bool, scale: float, rationalise: bool
) -> float:
    term_gap = TERM_GAP * scale
    coeff_gap = COEFF_GAP * scale
    fs = FONT_SIZE * scale
    cw = CHAR_WIDTH_FACTOR

    if not is_first:
        try:
            op = "+" if bool(c >= 0) else "\u2212"
        except TypeError:
            op = "+"
        items.append(("text", x + term_gap / 2, 0.0, op, fs))
        x += term_gap

    coeff_str = _format_coeff(c, is_first, rationalise)
    if coeff_str:
        items.append(("text", x + len(coeff_str) * fs * cw / 2, 0.0, coeff_str, fs))
        x += len(coeff_str) * fs * cw + coeff_gap
    return x


def _layout_linear(lc: LinearCombination, scale: float, rationalise: bool = False):
    fs = FONT_SIZE * scale
    if not lc._terms:
        return [("text", 0.0, 0.0, "0", fs)], fs * 0.5, fs

    items: list[tuple] = []
    x = 0.0
    max_height = 0.0
    coeff_gap = COEFF_GAP * scale

    for i, (basis, c) in enumerate(lc._terms.items()):
        x = _layout_coeff_op(items, x, c, i == 0, scale, rationalise)
        b_items, b_w, b_h = _layout_basis(basis, x, 0.0, scale)
        items.extend(b_items)
        x += b_w + coeff_gap / 2
        max_height = max(max_height, b_h)

    return items, x, max(max_height, LEVEL_SPACING * scale)


# ── Layer 2: SVG Rendering ───────────────────────────────────────────────


def _render_svg(items: list[tuple], width: float, height: float, scale: float) -> str:
    pad = PADDING * scale
    svg_w = width + 2 * pad
    svg_h = height + 2 * pad
    r = NODE_RADIUS * scale
    ew = EDGE_WIDTH * scale
    nsw = NODE_STROKE_WIDTH

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{svg_w:.1f}" height="{svg_h:.1f}" '
        f'viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">'
    ]

    order = {"edge": 0, "node": 1, "text": 2}
    for item in sorted(items, key=lambda it: order[it[0]]):
        kind = item[0]
        if kind == "edge":
            _, x1, y1, x2, y2 = item
            parts.append(
                f'<line x1="{x1 + pad:.1f}" y1="{height - y1 + pad:.1f}" '
                f'x2="{x2 + pad:.1f}" y2="{height - y2 + pad:.1f}" '
                f'stroke="black" stroke-width="{ew:.1f}" stroke-linecap="round" />'
            )
        elif kind == "node":
            _, x, y, color_idx = item
            sx, sy = x + pad, height - y + pad
            color = COLORS[color_idx] if 0 <= color_idx < len(COLORS) else "black"
            if color_idx > 0:
                parts.append(
                    f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r:.1f}" '
                    f'fill="{color}" stroke="black" stroke-width="{nsw}" />'
                )
            else:
                parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r:.1f}" fill="black" />')
        else:
            _, x, y, text, font_size = item
            parts.append(
                f'<text x="{x + pad:.1f}" y="{height - y + pad:.1f}" '
                f'font-size="{font_size:.1f}" font-family="sans-serif" '
                f'text-anchor="middle" dominant-baseline="central">{text}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


# ── Layer 3: Public API ──────────────────────────────────────────────────


def _check_max_colors(obj: Any) -> None:
    if isinstance(obj, _TreeBase):
        if obj._max_color is not None and obj._max_color >= len(COLORS):
            raise ValueError(
                f"Cannot display labelled trees with more than {len(COLORS)} different colors."
            )
    elif isinstance(obj, _ForestBase):
        for t in obj._trees:
            _check_max_colors(t)
    elif isinstance(obj, Tensor):
        for f in obj._factors:
            _check_max_colors(f)
    elif isinstance(obj, LinearCombination):
        for b in obj._terms:
            _check_max_colors(b)


def _layout_single(obj: Any, scale: float, rationalise: bool):
    if isinstance(obj, LinearCombination):
        return _layout_linear(obj, scale, rationalise)
    if isinstance(obj, _BasisElement):
        return _layout_basis(obj, 0.0, 0.0, scale)
    text = str(obj)
    fs = FONT_SIZE * scale
    cw = CHAR_WIDTH_FACTOR
    w = len(text) * fs * cw
    return [("text", w / 2, 0.0, text, fs)], w, LEVEL_SPACING * scale


def to_svg(*objects: Any, scale: float = 1.0, rationalise: bool = False) -> str:
    """Generate an SVG string for one or more algebraic objects or labels."""
    if not objects:
        raise TypeError("to_svg() requires at least one argument.")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    for obj in objects:
        _check_max_colors(obj)

    if len(objects) == 1:
        items, w, h = _layout_single(objects[0], scale, rationalise)
        return _render_svg(items, w, h, scale)

    gap = DISPLAY_GAP * scale
    all_items: list[tuple] = []
    total_w = 0.0
    max_h = 0.0
    for i, obj in enumerate(objects):
        items, w, h = _layout_single(obj, scale, rationalise)
        all_items.extend(_shift_items_x(items, total_w))
        total_w += w
        max_h = max(max_h, h)
        if i < len(objects) - 1:
            total_w += gap
    return _render_svg(all_items, total_w, max_h, scale)


_to_svg = to_svg  # Internal alias used by Sphinx kauri-exec extension


def _in_jupyter() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except (ImportError, AttributeError):
        return False


def display(
    *objects: _AlgebraElement | str | int | float,
    scale: float = 1.0,
    file_name: str | None = None,
    rationalise: bool = False,
) -> None:
    """Display one or more tree-algebra objects as inline SVG (or save to file)."""
    if not objects:
        raise TypeError("display() requires at least one argument.")

    svg_str = to_svg(*objects, scale=scale, rationalise=rationalise)

    if file_name is not None:
        path = file_name if file_name.endswith(".svg") else f"{file_name}.svg"
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg_str)
        return

    if _in_jupyter():
        from IPython.display import SVG
        from IPython.display import display as ipy_display

        ipy_display(SVG(svg_str))
    else:
        print(" ".join(repr(obj) if not isinstance(obj, str) else obj for obj in objects))


__all__ = [
    "COLORS",
    "display",
    "format_expr",
    "register_formatter",
    "to_svg",
]
