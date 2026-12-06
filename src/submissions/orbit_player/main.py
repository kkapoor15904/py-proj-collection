import importlib
import traceback
from pathlib import Path

from vispy import app

from submissions.orbit_player import gui, params


def _refresh_scene(scene, view):
    for i, orbit_state in enumerate(scene.orbits):
        gui.update_orbit(i, orbit_state, view)


def main() -> None:
    canvas, view = gui.create_canvas()
    scene = gui.build_visuals(len(params.orbits), view)
    _refresh_scene(scene, view)

    params_file = Path(params.__file__)
    gui_file = Path(gui.__file__)
    last_content_params = params_file.read_bytes()
    last_content_gui = gui_file.read_bytes()

    def check_for_changes(event):
        nonlocal scene, last_content_params, last_content_gui

        current_content_params = params_file.read_bytes()
        current_content_gui = gui_file.read_bytes()

        params_changed = current_content_params != last_content_params
        gui_changed = current_content_gui != last_content_gui

        if not params_changed and not gui_changed:
            return

        last_content_params = current_content_params
        last_content_gui = current_content_gui

        try:
            importlib.reload(params)
            orbit_count = len(params.orbits)
            orbit_count_changed = orbit_count != len(scene.orbits)

            if gui_changed:
                importlib.reload(gui)

            if gui_changed or orbit_count_changed:
                scene = gui.build_visuals(orbit_count, view)

            _refresh_scene(scene, view)
            canvas.update()

            if gui_changed:
                print("Scene rebuilt from gui.py")
            elif orbit_count_changed:
                print(f"Scene rebuilt ({orbit_count} orbit(s))")
            else:
                print("Geometry updated!")
        except Exception:
            traceback.print_exc()

    timer = app.Timer(
        interval=0.25,
        connect=check_for_changes,
        start=True,
    )

    app.run()


if __name__ == "__main__":
    main()