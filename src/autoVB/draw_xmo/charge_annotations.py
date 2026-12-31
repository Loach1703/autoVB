"""Screen-facing charge text and optional rings for static PyVista images."""

import numpy as np

CHARGE_STROKE_RATIO = 0.1
CHARGE_GAP_PX = 4.0
_DIAGONAL = np.array([0.38, 0.42]) / np.hypot(0.38, 0.42)


def _choose_label_center(anchor, atom_radius, label_radius, starts, ends, radii,
                         panel_half_size):
    """在屏幕像素坐标中选择最近的空位，拥挤时选择重叠最少的位置。"""
    preferred = np.arctan2(_DIAGONAL[1], _DIAGONAL[0])
    turns = np.array([0, *[step for i in range(1, 8) for step in (i, -i)], 8])
    angles = preferred + turns * np.pi / 8
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    distances = atom_radius + label_radius + CHARGE_GAP_PX + np.array([0, 8, 16, 24, 32])
    candidates = anchor + (distances[:, None, None] * directions).reshape(-1, 2)

    # 原子球和已放置的电荷用圆表示，键用带半径的线段表示。
    segments = ends - starts
    lengths_squared = np.sum(segments**2, axis=1)
    relative = candidates[:, None, :] - starts
    fraction = np.sum(relative * segments, axis=2) / np.where(lengths_squared > 0, lengths_squared, 1)
    closest = relative - np.clip(fraction, 0, 1)[..., None] * segments
    overlap = np.maximum(0, label_radius + radii + CHARGE_GAP_PX - np.linalg.norm(closest, axis=2))
    outside = np.maximum(0, np.abs(candidates) + label_radius + CHARGE_GAP_PX - panel_half_size)
    penalties = np.sum(overlap**2, axis=1) + 4 * np.sum(outside**2, axis=1)
    clear = np.flatnonzero(penalties < 1e-12)
    return candidates[clear[0] if clear.size else np.argmin(penalties)]


def add_png_charge_labels(plotter, atom_positions, notes, *, atom_radii, color, circle,
                          parallel_scale, panel_size, screen_right, screen_up,
                          focal_point, obstacles):
    """将电荷标记放在对应原子附近，避开投影中的原子球和键。"""
    import pyvista as pv
    from vtkmodules.vtkRenderingCore import vtkTextActor, vtkTextRenderer

    rgb = tuple(int(color[index:index + 2], 16) / 255 for index in (1, 3, 5))
    dpi = plotter.render_window.GetDPI()
    world_per_pixel = 2 * parallel_scale / panel_size
    axes = np.stack((screen_right, screen_up))
    starts = np.array([(start - focal_point) @ axes.T / world_per_pixel
                       for start, _, _ in obstacles]).reshape(-1, 2)
    ends = np.array([(end - focal_point) @ axes.T / world_per_pixel
                     for _, end, _ in obstacles]).reshape(-1, 2)
    radii = np.array([radius / world_per_pixel for _, _, radius in obstacles])
    renderer = vtkTextRenderer.GetInstance()
    for atom_position, atom_radius, note in zip(atom_positions, atom_radii, notes):
        label = note.replace("-", "−")
        actor = vtkTextActor()
        actor.SetInput(label)
        coordinate = actor.GetPositionCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(30)
        prop.BoldOn()
        prop.SetColor(*rgb)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        bounds = [0, 0, 0, 0]
        renderer.GetBoundingBox(prop, label, bounds, dpi)
        half_widths = np.array([bounds[1] - bounds[0] + 1, bounds[3] - bounds[2] + 1]) / 2
        label_radius = float(np.linalg.norm(half_widths))
        if circle:
            radius_px = max(half_widths) + 6
            stroke_px = CHARGE_STROKE_RATIO * prop.GetFontSize() * dpi / 72
            label_radius = radius_px + stroke_px / 2
        anchor = (atom_position - focal_point) @ axes.T / world_per_pixel
        center = _choose_label_center(
            anchor, atom_radius / world_per_pixel, label_radius,
            starts, ends, radii, panel_size / 2,
        )
        position = atom_position + (center - anchor) @ axes * world_per_pixel
        starts = np.vstack((starts, center))
        ends = np.vstack((ends, center))
        radii = np.append(radii, label_radius)
        coordinate.SetValue(*position)
        plotter.add_actor(actor, reset_camera=False, pickable=False, render=False)
        if circle:
            radius = radius_px * world_per_pixel
            angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            points = (position + radius * (np.cos(angles)[:, None] * screen_right
                                           + np.sin(angles)[:, None] * screen_up))
            # A tube keeps its screen width when SSAA downsamples the screenshot.
            ring = pv.lines_from_points(points, close=True).tube(
                radius=stroke_px * world_per_pixel / 2, n_sides=12,
            )
            plotter.add_mesh(ring, color=color, lighting=False, pickable=False, render=False)
