"""Rewrite the image-path prefix of a dataset JSON.

The released split files use the prefix `./datasets/genimage/`. If your GenImage copy lives elsewhere,
run e.g.:

    python preprocessing/relocate_json.py \
        --src preprocessing/splits/gen_stable_diffusion_v_1_4_10k.json \
        --dst preprocessing/dataset_json/gen_stable_diffusion_v_1_4_10k.json \
        --old ./datasets/genimage/ --new /path/to/genimage/
"""
import argparse
import json


def relocate(node, old, new):
    if isinstance(node, dict):
        return {k: relocate(v, old, new) for k, v in node.items()}
    if isinstance(node, list):
        return [new + p[len(old):] if isinstance(p, str) and p.startswith(old) else p for p in node]
    return node


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--old", default="./datasets/genimage/")
    parser.add_argument("--new", required=True)
    args = parser.parse_args()
    with open(args.src) as f:
        data = json.load(f)
    with open(args.dst, "w") as f:
        json.dump(relocate(data, args.old, args.new), f, indent=1)
    print(f"Saved {args.dst}")
