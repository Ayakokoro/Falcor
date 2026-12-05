"""Run the standalone voxel baker with its normal command-line arguments."""
from pathlib import Path
import os
import subprocess
import sys

if 'm' in globals():
    print("Bake with LargeSceneVoxelization, then open scripts/Voxelization.py in Mogwai to render the .bin file.")
elif __name__ == "__main__":
    build = Path(__file__).resolve().parents[1] / "LargeSceneVoxelization" / "build"
    baker = build / "Release" / "LargeSceneVoxelization.exe" if os.name == "nt" else build / "LargeSceneVoxelization"
    if not baker.is_file():
        sys.exit(f"Build the standalone LargeSceneVoxelization target first: {baker}")
    sys.exit(subprocess.call([str(baker), *sys.argv[1:]]))
