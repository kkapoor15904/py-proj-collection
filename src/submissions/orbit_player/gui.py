from dataclasses import dataclass

import numpy as np
from vispy import scene
from vispy.scene.visuals import Arrow, Line, Markers, Plane, Sphere, Text

from submissions.orbit_player import params
from submissions.orbit_player.utils import normalize_vct

LENGTH_SCALE = 1e-4
ARROW_LABEL_SIZE = 10
ARROW_LABEL_DISTANCE_FACTOR = 1.09
FOCAL_ORIGIN = np.zeros(3)
EARTH_RADIUS = 6378
VECTOR_LENGTH_SCALE = EARTH_RADIUS * 1.2 * LENGTH_SCALE


def _initialize_new_orbit(index, orbit_line, view):
    h_arrow, h_label = _create_arrow_with_label("red", f"h{index + 1}", view)

    e_arrow, e_label = _create_arrow_with_label("green", f"e{index + 1}", view)

    p_arrow, p_label = _create_arrow_with_label("blue", f"p{index + 1}", view)

    r_arrow, r_label = _create_arrow_with_label("yellow", f"r{index + 1}", view)

    nodal_points = Markers(
        face_color="yellow",
        edge_color="white",
        edge_width=1,
        size=10,
        parent=view.scene,
    )

    line_of_nodes = Line(
        parent=view.scene,
        color="yellow",
        width=2,
    )

    an_label = Text(
        text=f"AN{index + 1}",
        color="yellow",
        font_size=ARROW_LABEL_SIZE,
        anchor_x="center",
        anchor_y="bottom",
        parent=view.scene,
    )

    dn_label = Text(
        text=f"DN{index + 1}",
        color="yellow",
        font_size=ARROW_LABEL_SIZE,
        anchor_x="center",
        anchor_y="bottom",
        parent=view.scene,
    )

    return OrbitSceneState(
        orbit_line=orbit_line,
        h_arrow=h_arrow,
        e_arrow=e_arrow,
        p_arrow=p_arrow,
        p_label=p_label,
        h_label=h_label,
        e_label=e_label,
        r_arrow=r_arrow,
        r_label=r_label,
        nodal_points=nodal_points,
        an_label=an_label,
        dn_label=dn_label,
        line_of_nodes=line_of_nodes,
    )


def _create_arrow_with_label(color, label, view):
    arrow = scene.visuals.Arrow(
        arrow_size=15,
        width=5,
        parent=view.scene,
        color=color,
        arrow_color=color,
        connect="strip",
    )

    label_vis = scene.visuals.Text(
        text=label,
        color=color,
        font_size=ARROW_LABEL_SIZE,
        anchor_x="center",
        anchor_y="bottom",
        parent=view.scene,
    )

    return arrow, label_vis


def _detach(node):
    node.parent = None


def _attach(node, parent):
    if node.parent is not parent:
        node.parent = parent


def _update_arrow_position(arrow, label, pos):
    arrow.set_data(
        pos=pos,
        arrows=pos.reshape(1, 6).copy(),
        connect="strip",
    )
    label.pos = pos[-1] * ARROW_LABEL_DISTANCE_FACTOR


@dataclass
class SceneState:
    earth: Sphere
    ECI_plane: Plane
    orbits: list[OrbitSceneState]


@dataclass
class OrbitSceneState:
    """Handles to visuals that ``update_visuals`` refreshes from ``params``."""

    orbit_line: Line
    h_arrow: Arrow
    h_label: Text
    e_arrow: Arrow
    e_label: Text
    p_arrow: Arrow
    p_label: Text
    r_arrow: Arrow
    r_label: Text
    nodal_points: Markers
    line_of_nodes: Line
    an_label: Text
    dn_label: Text


def clear_scene(view):
    for child in list(view.scene.children):
        if child is not view.camera:
            child.parent = None


def create_canvas():
    canvas = scene.SceneCanvas(
        keys="interactive", size=(800, 600), bgcolor="black", show=True
    )
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(
        fov=45,
        azimuth=30,
        elevation=30,
    )
    return canvas, view


def build_visuals(N, view) -> SceneState:
    """Create (or recreate) all scene visuals. Extend here when adding new ones."""
    clear_scene(view)

    orbit_lines = []

    for i in range(N):
        orbit_lines.append(
            scene.visuals.Line(
                parent=view.scene,
                color="white",
                width=2,
            )
        )

    earth = scene.visuals.Sphere(
        radius=EARTH_RADIUS * LENGTH_SCALE,
        parent=view.scene,
    )

    plane = scene.visuals.Plane(
        width=20,
        height=20,
        # width_segments=10,
        # height_segments=10,
        direction="+z",
        color=(0.5, 0.5, 0.5, 0.4),
        # edge_color=(1, 1, 1, 0.3),
        parent=view.scene,
    )

    orbits = []

    for i in range(N):
        orbits.append(_initialize_new_orbit(i, orbit_lines[i], view))

    # scene.visuals.XYZAxis(parent=view.scene)

    return SceneState(earth, plane, orbits)


def update_orbit(index: int, state: OrbitSceneState, view):
    """Push ``params`` into existing visuals. Add update logic for new fields here."""
    orbit = params.orbits[index]
    trajectory = orbit.calculate_trajectory()
    scaled_r = trajectory.r_E.astype(np.float32, copy=False) * LENGTH_SCALE

    h_pos = (
        np.array([FOCAL_ORIGIN, normalize_vct(orbit.h_vct_inertial)], dtype=np.float32)
    ) * VECTOR_LENGTH_SCALE

    # ê points to periapsis on the drawn orbit (not the maneuver point unless f0 = 0 there).
    peri_idx = int(np.argmin(np.linalg.norm(trajectory.r_E, axis=1)))
    e_pos = np.array([FOCAL_ORIGIN, scaled_r[peri_idx]], dtype=np.float32)

    p_pos = (
        np.array([FOCAL_ORIGIN, normalize_vct(orbit.p_vct_inertial)], dtype=np.float32)
    ) * VECTOR_LENGTH_SCALE

    # Radius at epoch (start of plotted trajectory / impulsive-burn position when set).
    r_epoch = orbit.epoch_r_E if orbit.epoch_r_E is not None else trajectory.r_E[0]
    r_pos = np.array(
        [FOCAL_ORIGIN, r_epoch.astype(np.float32) * LENGTH_SCALE],
        dtype=np.float32,
    )

    state.orbit_line.set_data(pos=scaled_r)

    _update_arrow_position(state.h_arrow, state.h_label, h_pos)
    _update_arrow_position(state.r_arrow, state.r_label, r_pos)

    # Circular orbits have no eccentricity or semi-latus rectum direction.
    eccentricity_nodes = (
        state.e_arrow,
        state.e_label,
        state.p_arrow,
        state.p_label,
    )
    if orbit.e == 0:
        for node in eccentricity_nodes:
            _detach(node)
    else:
        for node in eccentricity_nodes:
            _attach(node, view.scene)
        _update_arrow_position(state.e_arrow, state.e_label, e_pos)
        _update_arrow_position(state.p_arrow, state.p_label, p_pos)

    # Equatorial orbits have no ascending or descending node.
    node_visuals = (
        state.an_label,
        state.dn_label,
        state.nodal_points,
        state.line_of_nodes,
    )
    if orbit.inc == 0:
        for node in node_visuals:
            _detach(node)
    else:
        for node in node_visuals:
            _attach(node, view.scene)
        state.an_label.pos = (
            orbit.ascending_node * ARROW_LABEL_DISTANCE_FACTOR * LENGTH_SCALE
        )
        state.dn_label.pos = (
            orbit.descending_node * ARROW_LABEL_DISTANCE_FACTOR * LENGTH_SCALE
        )
        line_of_nodes = (
            np.vstack([orbit.ascending_node, orbit.descending_node]) * LENGTH_SCALE
        )
        state.nodal_points.set_data(pos=line_of_nodes)
        state.line_of_nodes.set_data(pos=line_of_nodes)
    # view.camera.set_range()
