"""Build the simulation-only actor trigger with the existing Noetic image."""
from pathlib import Path
import subprocess


def build():
    src=Path(__file__).resolve().parent
    target=src.parent/"runs"/"door_build"
    target.mkdir(parents=True,exist_ok=True)
    subprocess.run([
        "docker","run","--rm","--network","none",
        "--mount",f"type=bind,source={src},target=/source,readonly",
        "--mount",f"type=bind,source={target},target=/build",
        "social-nav-noetic:dev","bash","-lc",
        "g++ -std=c++17 -shared -fPIC /source/door_trigger.cpp "
        "-o /build/libdoor_trigger.so $(pkg-config --cflags --libs gazebo)"
    ],check=True)
    return target/"libdoor_trigger.so"


if __name__=="__main__":
    print(build())
