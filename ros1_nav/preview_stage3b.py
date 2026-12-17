"""Draw one full-size photo-scene comparison. Pass --show for a local interactive view."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .stage3b_figures import ROUTES, PLUM, GREY, corridor, route_keys, style, trajectory
else:
    from stage3b_figures import ROUTES, PLUM, GREY, corridor, route_keys, style, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.show:
        plt.switch_backend("TkAgg")

    runs = Path(__file__).resolve().parents[1] / "runs"
    tracks = [
        trajectory(runs / "stage3b_photo_camera_pure01", baseline=True),
        trajectory(runs / "stage3b_photo_camera_slow01", baseline=True),
        trajectory(runs / "stage3b_photo_auto05"),
    ]
    scene = tracks[-1]
    subject = (scene["subject_x"][0], scene["subject_y"][0])
    photographer = (scene["person_x"][0], scene["person_y"][0])
    spec = style.panel(180, height_mm=162, body_pt=10.5)
    style.apply_style(spec)
    plt.rcParams.update({"savefig.bbox": None, "axes.unicode_minus": True,
                         "path.simplify": False, "font.family": "Arial"})
    fig = plt.figure(figsize=spec.figsize, dpi=100)
    fig.canvas.manager.set_window_title("Stage 3B | Photo scene")
    ax = fig.add_axes([.114, .105, .86, .803])
    corridor(ax, list(zip(tracks, ROUTES)), 1.75, subject)
    ax.set_yticks([-.5 * i for i in range(3, -4, -1)])
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(False)
    fig.legend(handles=route_keys(), loc="upper center", bbox_to_anchor=(.535,.985),
               ncol=3, frameon=False, handlelength=2.8, columnspacing=1.8)
    for xy, label in [(subject, "Subject"), (photographer, "Photographer")]:
        ax.annotate(label, xy, xytext=(10,0), textcoords="offset points",
                    va="center", color=PLUM)
    for x, name in [(0, "Start"), (4, "Goal")]:
        ax.annotate(name, (x,0), xytext=(0,19), textcoords="offset points",
                    ha="center", color=GREY)
    fig.canvas.draw()
    if style.landed_report(fig, spec, verbose=False)[1]:
        raise ValueError("Check text sizes before exporting")
    out = runs / "stage3b_comparison" / "preview" / "photo_routes"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_name("photo_routes_preview.png"), dpi=145)
    print(out, [len(track["x"]) for track in tracks])
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
