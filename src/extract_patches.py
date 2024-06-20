import openslide
import numpy as np
import h5py
import argparse

def extract_patches(wsi_path, output_path, patch_size=256, stride=128):
    slide = openslide.OpenSlide(wsi_path)
    width, height = slide.dimensions

    patches = []
    for y in range(0, height - patch_size, stride):
        for x in range(0, width - patch_size, stride):
            patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
            patches.append(np.array(patch))

    patches = np.array(patches)

    with h5py.File(output_path, "w") as f:
        f.create_dataset("patches", data=patches, compression="gzip")

    print(f"Saved {len(patches)} patches to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    args = parser.parse_args()

    extract_patches(args.wsi, args.output, args.patch_size, args.stride)