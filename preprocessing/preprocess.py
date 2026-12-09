# date: 2025-08-08
# description: Data pre-processing script for AIGC dataset.

"""
Original dataset structure before the preprocessing:

- genimage
    - ADM
        - imagenet_ai_0508_adm
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - glide
        - imagenet_glide
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - Midjourney
        - imagenet_midjourney
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - BigGAN
        - imagenet_ai_0419_biggan
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - VQDM
        - imagenet_ai_0419_vqdm
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - stable_diffusion_v_1_4
        - imagenet_ai_0419_sdv4
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - stable_diffusion_v_1_5
        - imagenet_ai_0419_sdv5
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - wukong
        - imagenet_ai_0424_wukong
            - train
                - ai
                - nature
            - val
                - ai
                - nature

- Chameleon
    - test
        - 0_real
        - 1_fake
        
- AIGCDetectionBenchMark
    - test
        - ADM
            - 0_real
            - 1_fake
        - biggan
            - 0_real
            - 1_fake
        - cyclegan
            - apple
                - 0_real    
                - 1_fake
                ...
"""
import yaml
import os
from pathlib import Path
import sys

# Root directory that contains the raw IMDL benchmark images (CocoGlide, IMD2020, Columbia, ...).
IMDL_IMAGE_ROOT = os.environ.get("IMDL_IMAGE_ROOT", "./datasets/IMDL")


def _read_paths_from_txt(txt_path, prefix_path, path_column=0):
    if not Path(txt_path).exists():
        raise FileNotFoundError(f"List file not found: {txt_path}")

    image_paths = []
    with open(txt_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            cols = [col.strip() for col in line.split(',')]
            if len(cols) <= path_column:
                continue
            rel_path = cols[path_column]
            if not rel_path:
                continue
            image_paths.append(os.path.join(prefix_path, rel_path))
    return image_paths


def _read_last_jpg_paths_from_txt(txt_path, prefix_path):
    if not Path(txt_path).exists():
        raise FileNotFoundError(f"List file not found: {txt_path}")

    image_paths = []
    with open(txt_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            cols = [col.strip() for col in line.split(',')]
            if len(cols) == 0:
                continue

            # Use the right-most column as-is to preserve paths like "0jpg/...".
            last_col = cols[-1]
            if not last_col:
                continue

            rel_path = last_col
            image_paths.append(os.path.join(prefix_path, rel_path))

    return image_paths


def _is_image_file(file_name):
    return Path(file_name).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect_real_fake_images(split_root):
    real_files = []
    fake_files = []

    if not Path(split_root).exists():
        return real_files, fake_files

    for current_root, _, files in os.walk(split_root):
        leaf_name = Path(current_root).name
        if leaf_name not in {"0_real", "1_fake"}:
            continue

        target = real_files if leaf_name == "0_real" else fake_files
        for file_name in files:
            if _is_image_file(file_name):
                target.append(os.path.join(current_root, file_name))

    return real_files, fake_files


def _dump_json(json_path, payload):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump(payload, json_file, indent=4)

def preprocess_genimage(sub_dataset_path, sub_dataset_name):
    gen_real_train = Path(os.path.join(sub_dataset_path, "train", "nature"))
    gen_fake_train = Path(os.path.join(sub_dataset_path, "train", "ai"))
    gen_real_test = Path(os.path.join(sub_dataset_path, "val", "nature"))
    gen_fake_test = Path(os.path.join(sub_dataset_path, "val", "ai"))

    gen_real_train_files = [os.path.join(gen_real_train, f) for f in os.listdir(gen_real_train)]
    gen_fake_train_files = [os.path.join(gen_fake_train, f) for f in os.listdir(gen_fake_train)]
    gen_real_test_files = [os.path.join(gen_real_test, f) for f in os.listdir(gen_real_test)]
    gen_fake_test_files = [os.path.join(gen_fake_test, f) for f in os.listdir(gen_fake_test)]

    json_path = f'./dataset_json/gen_{sub_dataset_name}.json'
    # Create the directory if it does not exist
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"gen_{sub_dataset_name}": {
                f"gen_real": {
                    "train": gen_real_train_files,
                    "test": gen_real_test_files
                },
                f"gen_fake": {
                    "train": gen_fake_train_files,
                    "test": gen_fake_test_files
                }
            }
        }, json_file, indent=4)

def preprocess_chameleon(sub_dataset_path, sub_dataset_name):
    # Placeholder for chameleon preprocessing logic
    chameleon_real_test = Path(os.path.join(sub_dataset_path, "test", "0_real"))
    chameleon_fake_test = Path(os.path.join(sub_dataset_path, "test", "1_fake"))

    chameleon_real_test_files = [os.path.join(chameleon_real_test, f) for f in os.listdir(chameleon_real_test)]
    chameleon_fake_test_files = [os.path.join(chameleon_fake_test, f) for f in os.listdir(chameleon_fake_test)]    

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    # Create the directory if it does not exist
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_real": {
                    "test": chameleon_real_test_files
                },
                f"{sub_dataset_name}_fake": {
                    "test": chameleon_fake_test_files
                }
            }
        }, json_file, indent=4)


def preprocess_wildrf(sub_dataset_path, sub_dataset_name):
    dataset_root = Path(sub_dataset_path)
    if not (dataset_root / "train").exists() and (dataset_root / "WildRF").exists():
        dataset_root = dataset_root / "WildRF"

    train_root = dataset_root / "train"
    val_root = dataset_root / "val"
    test_root = dataset_root / "test"

    train_real_files, train_fake_files = _collect_real_fake_images(train_root)
    val_real_files, val_fake_files = _collect_real_fake_images(val_root)
    test_real_files, test_fake_files = _collect_real_fake_images(test_root)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_real": {
                    "train": train_real_files,
                    "val": val_real_files,
                    "test": test_real_files,
                },
                f"{sub_dataset_name}_fake": {
                    "train": train_fake_files,
                    "val": val_fake_files,
                    "test": test_fake_files,
                }
            }
        }, json_file, indent=4)


def preprocess_socialrf(sub_dataset_path, sub_dataset_name):
    dataset_root = Path(sub_dataset_path)
    if not (dataset_root / "0_real").exists() and (dataset_root / "SocialRF").exists():
        dataset_root = dataset_root / "SocialRF"

    real_files, fake_files = _collect_real_fake_images(dataset_root)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_real": {
                    "test": real_files,
                },
                f"{sub_dataset_name}_fake": {
                    "test": fake_files,
                }
            }
        }, json_file, indent=4)


def preprocess_communityai(sub_dataset_path, sub_dataset_name):
    dataset_root = Path(sub_dataset_path)
    if not (dataset_root / "0_real").exists() and (dataset_root / "CommunityAI").exists():
        dataset_root = dataset_root / "CommunityAI"

    real_files, fake_files = _collect_real_fake_images(dataset_root)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_real": {
                    "test": real_files,
                },
                f"{sub_dataset_name}_fake": {
                    "test": fake_files,
                }
            }
        }, json_file, indent=4)
        
def preprocess_aigcdetectionbenchmark(sub_dataset_path, sub_dataset_name):
    if sub_dataset_name.count("/") > 0:
        sub_dataset_name = sub_dataset_name.replace("/", "_")
    real_test = Path(os.path.join(sub_dataset_path, "0_real"))
    fake_test = Path(os.path.join(sub_dataset_path, "1_fake"))

    real_test_files = [os.path.join(real_test, f) for f in os.listdir(real_test)]
    fake_test_files = [os.path.join(fake_test, f) for f in os.listdir(fake_test)]

    json_path = f'./dataset_json/aigcdetectionbenchmark_{sub_dataset_name}.json'
    # Create the directory if it does not exist
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"aigcdetectionbenchmark_{sub_dataset_name}": {
                f"aigcdetectionbenchmark_real": {
                    "train": real_test_files,
                    "test": real_test_files
                },
                f"aigcdetectionbenchmark_fake": {
                    "train": fake_test_files,
                    "test": fake_test_files
                }
            }
        }, json_file, indent=4)


def preprocess_fantasticreality(dataset_root_path, sub_dataset_name):
    auth_train_txt_path = Path(os.path.join(dataset_root_path, "FantasticReality_auth_train.txt"))
    auth_valid_txt_path = Path(os.path.join(dataset_root_path, "FantasticReality_auth_valid.txt"))
    tamp_train_txt_path = Path(os.path.join(dataset_root_path, "FantasticReality_tamp_train.txt"))
    tamp_valid_txt_path = Path(os.path.join(dataset_root_path, "FantasticReality_tamp_valid.txt"))

    # prefix_path = "./dataset/IMDL/FantasticReality_v1"
    prefix_path = f"{IMDL_IMAGE_ROOT}/FantasticReality_v1"
    # txt format: image_path, mask_path, jpg_path -> use image_path only
    auth_train_files = _read_paths_from_txt(auth_train_txt_path, prefix_path, path_column=0)
    auth_valid_files = _read_paths_from_txt(auth_valid_txt_path, prefix_path, path_column=0)
    tamp_train_files = _read_paths_from_txt(tamp_train_txt_path, prefix_path, path_column=0)
    tamp_valid_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_valid_files
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_valid_files
                }
            }
        }, json_file, indent=4)

def preprocess_patch_size_multi_grid_dataaug(dataset_root_path, sub_dataset_name):
    fake_1_paths = os.listdir(os.path.join(dataset_root_path, "fake_1/imgs"))
    fake_2_paths = os.listdir(os.path.join(dataset_root_path, "fake_2/imgs"))
    fake_3_paths = os.listdir(os.path.join(dataset_root_path, "fake_3/imgs"))
    fake_4_paths = os.listdir(os.path.join(dataset_root_path, "fake_4/imgs"))
    real_path = os.listdir(os.path.join(dataset_root_path, "real"))
    
    prefix_path = dataset_root_path
    auth_train_files = [os.path.join(prefix_path, "real", f) for f in real_path]
    tamp_train_files = [os.path.join(prefix_path, "fake_1/imgs", f) for f in fake_1_paths] + \
                       [os.path.join(prefix_path, "fake_2/imgs", f) for f in fake_2_paths] + \
                       [os.path.join(prefix_path, "fake_3/imgs", f) for f in fake_3_paths] + \
                       [os.path.join(prefix_path, "fake_4/imgs", f) for f in fake_4_paths]

    test_source_json_path = './dataset_json/gen_stable_diffusion_v_1_4.json'
    if not Path(test_source_json_path).exists():
        raise FileNotFoundError(f"Test source JSON not found: {test_source_json_path}")

    with open(test_source_json_path, 'r') as test_source_file:
        import json
        test_source_json = json.load(test_source_file)

    source_key = "gen_stable_diffusion_v_1_4"
    if source_key not in test_source_json:
        raise KeyError(f"Missing key in test source JSON: {source_key}")

    auth_test_files = test_source_json[source_key]["gen_real"]["test"]
    tamp_test_files = test_source_json[source_key]["gen_fake"]["test"]
                       
    json_path = f'./dataset_json/{sub_dataset_name}.json'
    # import pdb; pdb.set_trace()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_test_files,
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_test_files,
                }
            }
        }, json_file, indent=4)

def preprocess_ablation_study_dataset_n4(dataset_root_path, sub_dataset_name):
    fake_1_paths = os.listdir(os.path.join(dataset_root_path, "fake_n4/imgs"))
    real_path = os.listdir(os.path.join(dataset_root_path, "real"))
    
    prefix_path = dataset_root_path
    auth_train_files = [os.path.join(prefix_path, "real", f) for f in real_path]
    tamp_train_files = [os.path.join(prefix_path, "fake_n4/imgs", f) for f in fake_1_paths]

    test_source_json_path = './dataset_json/gen_stable_diffusion_v_1_4.json'
    if not Path(test_source_json_path).exists():
        raise FileNotFoundError(f"Test source JSON not found: {test_source_json_path}")

    with open(test_source_json_path, 'r') as test_source_file:
        import json
        test_source_json = json.load(test_source_file)

    source_key = "gen_stable_diffusion_v_1_4"
    if source_key not in test_source_json:
        raise KeyError(f"Missing key in test source JSON: {source_key}")

    auth_test_files = test_source_json[source_key]["gen_real"]["test"]
    tamp_test_files = test_source_json[source_key]["gen_fake"]["test"]
                       
    json_path = f'./dataset_json/{sub_dataset_name}.json'
    # import pdb; pdb.set_trace()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_test_files,
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_test_files,
                }
            }
        }, json_file, indent=4)

def preprocess_ablation_study_dataset_n2(dataset_root_path, sub_dataset_name):
    fake_1_paths = os.listdir(os.path.join(dataset_root_path, "fake_n2/imgs"))
    real_path = os.listdir(os.path.join(dataset_root_path, "real"))
    
    prefix_path = dataset_root_path
    auth_train_files = [os.path.join(prefix_path, "real", f) for f in real_path]
    tamp_train_files = [os.path.join(prefix_path, "fake_n2/imgs", f) for f in fake_1_paths]

    test_source_json_path = './dataset_json/gen_stable_diffusion_v_1_4.json'
    if not Path(test_source_json_path).exists():
        raise FileNotFoundError(f"Test source JSON not found: {test_source_json_path}")

    with open(test_source_json_path, 'r') as test_source_file:
        import json
        test_source_json = json.load(test_source_file)

    source_key = "gen_stable_diffusion_v_1_4"
    if source_key not in test_source_json:
        raise KeyError(f"Missing key in test source JSON: {source_key}")

    auth_test_files = test_source_json[source_key]["gen_real"]["test"]
    tamp_test_files = test_source_json[source_key]["gen_fake"]["test"]
                       
    json_path = f'./dataset_json/{sub_dataset_name}.json'
    # import pdb; pdb.set_trace()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_test_files,
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_test_files,
                }
            }
        }, json_file, indent=4)

def preprocess_casia_v2(dataset_root_path, sub_dataset_name):
    auth_train_txt_path = Path(os.path.join(dataset_root_path, "CASIA_v2_auth_train.txt"))
    auth_valid_txt_path = Path(os.path.join(dataset_root_path, "CASIA_v2_auth_valid.txt"))
    tamp_train_txt_path = Path(os.path.join(dataset_root_path, "CASIA_v2_tamp_train.txt"))
    tamp_valid_txt_path = Path(os.path.join(dataset_root_path, "CASIA_v2_tamp_valid.txt"))

    # prefix_path = ".dataset/IMDL/CASIA"
    prefix_path = f"{IMDL_IMAGE_ROOT}/CASIA"
    # txt format: image_path, mask_path, jpg_path -> use image_path only
    auth_train_files = _read_paths_from_txt(auth_train_txt_path, prefix_path, path_column=0)
    auth_valid_files = _read_paths_from_txt(auth_valid_txt_path, prefix_path, path_column=0)
    tamp_train_files = _read_paths_from_txt(tamp_train_txt_path, prefix_path, path_column=0)
    tamp_valid_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_valid_files
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_valid_files
                }
            }
        }, json_file, indent=4)


def preprocess_columbia(dataset_root_path, sub_dataset_name):
    auth_txt_path = Path(os.path.join(dataset_root_path, "Columbia_auth.txt"))
    tamp_txt_path = Path(os.path.join(dataset_root_path, "Columbia_tamp.txt"))

    # prefix_path = ".dataset/IMDL/Columbia"
    prefix_path = f"{IMDL_IMAGE_ROOT}/Columbia Uncompressed Image Splicing Detection"
    # txt format: image_path, mask_path, jpg_path -> use image_path only
    auth_files = _read_paths_from_txt(auth_txt_path, prefix_path, path_column=0)
    tamp_files = _read_paths_from_txt(tamp_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_files
                }
            }
        }, json_file, indent=4)


def preprocess_coverage(dataset_root_path, sub_dataset_name):
    auth_txt_path = Path(os.path.join(dataset_root_path, "COVERAGE_auth.txt"))
    fake_txt_path = Path(os.path.join(dataset_root_path, "COVERAGE_tamp.txt"))

    # Try dataset_root_path first. If jpg folder is not there, use common DB root.
    prefix_path = dataset_root_path
    if not Path(os.path.join(prefix_path, "jpg")).exists():
        prefix_path = f"{IMDL_IMAGE_ROOT}/COVERAGE"

    auth_files = _read_last_jpg_paths_from_txt(auth_txt_path, prefix_path)
    fake_files = _read_last_jpg_paths_from_txt(fake_txt_path, prefix_path)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": fake_files
                }
            }
        }, json_file, indent=4)


def preprocess_cocoglide(dataset_root_path, sub_dataset_name):
    auth_txt_path = Path(os.path.join(dataset_root_path, "CocoGlide_auth.txt"))
    tamp_txt_path = Path(os.path.join(dataset_root_path, "CocoGlide_tamp.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = dataset_root_path
    if not Path(os.path.join(prefix_path, "real")).exists():
        prefix_path = f"{IMDL_IMAGE_ROOT}/CocoGlide"

    # txt format: image_path, mask_path -> use image_path only
    auth_files = _read_paths_from_txt(auth_txt_path, prefix_path, path_column=0)
    tamp_files = _read_paths_from_txt(tamp_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_files
                }
            }
        }, json_file, indent=4)


def preprocess_nc16(dataset_root_path, sub_dataset_name):
    auth_txt_path = Path(os.path.join(dataset_root_path, "NC16_auth.txt"))
    tamp_txt_path = Path(os.path.join(dataset_root_path, "NC16_tamp.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = dataset_root_path
    if not Path(os.path.join(prefix_path, "probe")).exists():
        prefix_path = f"{IMDL_IMAGE_ROOT}/NC2016_Test"

    # txt format: image_path, ... -> use image_path only
    auth_files = _read_paths_from_txt(auth_txt_path, prefix_path, path_column=0)
    tamp_files = _read_paths_from_txt(tamp_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_files
                }
            }
        }, json_file, indent=4)


def preprocess_imd2020(dataset_root_path, sub_dataset_name):
    tamp_train_txt_path = Path(os.path.join(dataset_root_path, "IMD2020_tamp_train.txt"))
    tamp_valid_txt_path = Path(os.path.join(dataset_root_path, "IMD2020_tamp_valid.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = dataset_root_path
    if not Path(os.path.join(prefix_path, "0jpg")).exists():
        prefix_path = f"{IMDL_IMAGE_ROOT}/IMD2020"

    # IMD2020 txt format:
    # col 0: tampered image path
    # col 2: authentic image path
    auth_train_files = _read_paths_from_txt(tamp_train_txt_path, prefix_path, path_column=2)
    auth_valid_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=2)
    tamp_train_files = _read_paths_from_txt(tamp_train_txt_path, prefix_path, path_column=0)
    tamp_valid_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "train": auth_train_files,
                    "test": auth_valid_files
                },
                f"{sub_dataset_name}_tamp": {
                    "train": tamp_train_files,
                    "test": tamp_valid_files
                }
            }
        }, json_file, indent=4)

def preprocess_comofod(dataset_root_path, sub_dataset_name):
    auth_test_txt_path = Path(os.path.join(dataset_root_path, "CoMoFoD_auth.txt"))
    tamp_valid_txt_path = Path(os.path.join(dataset_root_path, "CoMoFoD_tamp.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = dataset_root_path
    if not Path(os.path.join(prefix_path, "0jpg")).exists():
        prefix_path = f"{IMDL_IMAGE_ROOT}/IMD2020"

    # IMD2020 txt format:
    # col 0: tampered image path
    # col 2: authentic image path
    auth_test_files = _read_paths_from_txt(auth_test_txt_path, prefix_path, path_column=0)
    tamp_test_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_test_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_test_files
                }
            }
        }, json_file, indent=4)
        
def preprocess_grip(dataset_root_path, sub_dataset_name):
    auth_test_txt_path = Path(os.path.join(dataset_root_path, "GRIP_auth.txt"))
    tamp_valid_txt_path = Path(os.path.join(dataset_root_path, "GRIP_tamp.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = f"{IMDL_IMAGE_ROOT}/CMFDdb_grip"

    # IMD2020 txt format:
    # col 0: tampered image path
    # col 2: authentic image path
    auth_test_files = _read_paths_from_txt(auth_test_txt_path, prefix_path, path_column=0)
    tamp_test_files = _read_paths_from_txt(tamp_valid_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_test_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_test_files
                }
            }
        }, json_file, indent=4)
        
def preprocess_carvalho(dataset_root_path, sub_dataset_name):
    auth_test_txt_path = Path(os.path.join(dataset_root_path, "Carvalho_auth.txt"))
    tamp_test_txt_path = Path(os.path.join(dataset_root_path, "Carvalho_tamp.txt"))

    # Try dataset_root_path first. If image folders are not there, use common DB root.
    prefix_path = f"{IMDL_IMAGE_ROOT}/tifs-database"

    # IMD2020 txt format:
    # col 0: tampered image path
    # col 2: authentic image path
    auth_test_files = _read_paths_from_txt(auth_test_txt_path, prefix_path, path_column=0)
    tamp_test_files = _read_paths_from_txt(tamp_test_txt_path, prefix_path, path_column=0)

    json_path = f'./dataset_json/{sub_dataset_name}.json'
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"{sub_dataset_name}": {
                f"{sub_dataset_name}_auth": {
                    "test": auth_test_files
                },
                f"{sub_dataset_name}_tamp": {
                    "test": tamp_test_files
                }
            }
        }, json_file, indent=4)


def preprocess_forensynths_model(dataset_root_path, model_name, include_train=False, include_val=False, include_test=True):
    safe_model_name = model_name.replace('/', '_')
    json_path = f'./dataset_json/forensynths_{safe_model_name}.json'
    real_key = 'forensynths_real'
    fake_key = 'forensynths_fake'

    payload = {
        f'forensynths_{safe_model_name}': {
            real_key: {},
            fake_key: {},
        }
    }

    # Special handling for progan train/val: collect from all class folders
    if model_name == 'progan':
        for split_name, enabled in [('train', include_train), ('val', include_val)]:
            if not enabled:
                continue
            
            split_root = Path(dataset_root_path) / split_name
            all_real_files = []
            all_fake_files = []
            
            # Iterate through all class folders in train/val
            for class_folder in split_root.iterdir():
                if class_folder.is_dir() and class_folder.name not in {'download_trainset.sh', 'download_valset.sh'}:
                    real_files, fake_files = _collect_real_fake_images(class_folder)
                    all_real_files.extend(real_files)
                    all_fake_files.extend(fake_files)
            
            payload[f'forensynths_{safe_model_name}'][real_key][split_name] = all_real_files
            payload[f'forensynths_{safe_model_name}'][fake_key][split_name] = all_fake_files
        
        # Handle test split normally
        if include_test:
            split_root = Path(dataset_root_path) / 'test' / Path(model_name)
            real_files, fake_files = _collect_real_fake_images(split_root)
            payload[f'forensynths_{safe_model_name}'][real_key]['test'] = real_files
            payload[f'forensynths_{safe_model_name}'][fake_key]['test'] = fake_files
    else:
        # Normal handling for other models
        for split_name, enabled in [('train', include_train), ('val', include_val), ('test', include_test)]:
            if not enabled:
                continue

            split_root = Path(dataset_root_path) / split_name / Path(model_name)
            real_files, fake_files = _collect_real_fake_images(split_root)
            payload[f'forensynths_{safe_model_name}'][real_key][split_name] = real_files
            payload[f'forensynths_{safe_model_name}'][fake_key][split_name] = fake_files

    _dump_json(json_path, payload)


def preprocess_forensynths(dataset_root_path):
    model_specs = [
        ('biggan', False, False, True),
        ('crn', False, False, True),
        ('cyclegan', False, False, True),
        ('deepfake', False, False, True),
        ('gaugan', False, False, True),
        ('imle', False, False, True),
        ('progan', True, True, True),
        ('san', False, False, True),
        ('seeingdark', False, False, True),
        ('stargan', False, False, True),
        ('stylegan', False, False, True),
        ('stylegan2', False, False, True),
        ('whichfaceisreal', False, False, True),
    ]

    for model_name, include_train, include_val, include_test in model_specs:
        preprocess_forensynths_model(
            dataset_root_path=dataset_root_path,
            model_name=model_name,
            include_train=include_train,
            include_val=include_val,
            include_test=include_test,
        )
        
if __name__ == '__main__':
    # from config.yaml load parameters
    yaml_path = './config.yaml'
    
    # open the yaml file
    try:
        with open(yaml_path, 'r') as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Configuration file {yaml_path} not found.")
        sys.exit()       
         
    # Get the parameters
    dataset_name = config['preprocess']['dataset_name']['default']
    dataset_root_path = config['preprocess']['dataset_root_path']['default']
    
    # use dataset_name and dataset_root_path to get dataset_path
    if dataset_name in ["FantasticReality", "CASIA_v2", "Columbia", "COVERAGE", "CocoGlide", "NC16", "IMD2020", "CoMoFoD", "GRIP", "Carvalho", "ForenSynths", "WildRF", "SocialRF", "CommunityAI"]:
        dataset_path = Path(dataset_root_path)
    else:
        dataset_path = Path(os.path.join(dataset_root_path, dataset_name))
    
    ## GenImage
    if dataset_name == "genimage":
        sub_dataset_names = ["Midjourney", "stable_diffusion_v_1_4", "ADM", "glide", "wukong", "VQDM", "BigGAN"]
        sub_folder_names = ["imagenet_midjourney"
                            , "imagenet_ai_0419_sdv4"
                            , "imagenet_ai_0508_adm"
                            , "imagenet_glide"
                            , "imagenet_ai_0424_wukong"
                            , "imagenet_ai_0419_vqdm"
                            , "imagenet_ai_0419_biggan"]
        
        
        # sub_dataset_names = ["Midjourney", "stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "ADM", "glide", "wukong", "VQDM", "BigGAN"]
        # sub_folder_names = ["imagenet_midjourney"
        #                     , "imagenet_ai_0419_sdv4"
        #                     , "imagenet_ai_0419_sdv5"
        #                     , "imagenet_ai_0508_adm"
        #                     , "imagenet_glide"
        #                     , "imagenet_ai_0424_wukong"
        #                     , "imagenet_ai_0419_vqdm"
        #                     , "imagenet_ai_0419_biggan"]
        sub_dataset_paths = [Path(os.path.join(dataset_path, sub_dataset_name, sub_folder_name)) 
                            for sub_dataset_name, sub_folder_name in zip(sub_dataset_names, sub_folder_names)]
    elif dataset_name == "Chameleon":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "Chameleon"
    elif dataset_name == "AIGCDetectionBenchMark":
        sub_dataset_names = ["ADM", "biggan", "cyclegan/apple",
                             "cyclegan/horse", "cyclegan/horse", "cyclegan/orange",
                             "cyclegan/summer", "cyclegan/winter", "cyclegan/zebra",
                             "progan/airplane", "progan/bicycle", "progan/bird",
                             "progan/boat", "progan/bottle", "progan/bus",
                             "progan/car", "progan/cat", "progan/chair",
                             "progan/cow", "progan/diningtable", "progan/dog",
                             "progan/horse", "progan/motorbike", "progan/person",
                             "progan/pottedplant", "progan/sheep", "progan/sofa",
                             "progan/train", "progan/tvmonitor",
                             "DALLE2", "gaugan", "Glide", 
                             "Midjourney", "sd_xl",
                             "stable_diffusion_v_1_4", "stable_diffusion_v_1_5",
                             "stargan", "stylegan/bedroom", "stylegan/car", "stylegan/cat",
                             "stylegan2/car", "stylegan2/cat", "stylegan2/church", "stylegan2/horse",
                             "VQDM", "whichfaceisreal", "wukong"]
        sub_dataset_paths = [Path(os.path.join(dataset_path, "test", sub_dataset_name)) for sub_dataset_name in sub_dataset_names]
    elif dataset_name == "FantasticReality":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "FantasticReality"
    elif dataset_name == "CASIA_v2":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "CASIA_v2"
    elif dataset_name == "Columbia":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "Columbia"
    elif dataset_name == "COVERAGE":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "COVERAGE"
    elif dataset_name == "CocoGlide":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "CocoGlide"
    elif dataset_name == "NC16":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "NC16"
    elif dataset_name == "IMD2020":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "IMD2020"
    elif dataset_name == "CoMoFoD":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "CoMoFoD"
    elif dataset_name == "GRIP":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "GRIP"
    elif dataset_name == "Carvalho":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "Carvalho"
    elif dataset_name == "WildRF":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "WildRF"
    elif dataset_name == "SocialRF":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "SocialRF"
    elif dataset_name == "CommunityAI":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "CommunityAI"
    elif dataset_name == "ForenSynths":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "ForenSynths"
    elif dataset_name == "patch_size_multi_grid_dataaug":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "patch_size_multi_grid_dataaug"
    elif dataset_name == "patch_size_multi_grid_dataaug_5000":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "patch_size_multi_grid_dataaug_5000"
    elif dataset_name == "ablation_study_dataset_n2":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "ablation_study_dataset_n2"
    elif dataset_name == "ablation_study_dataset_n4":
        sub_dataset_paths = [dataset_path]
        sub_dataset_name = "ablation_study_dataset_n4"
    else:
        raise ValueError(f"Dataset {dataset_name} not recognized")
    
    # Check if dataset path exists
    if not Path(dataset_path).exists():
        print(f"Dataset path does not exist: {dataset_path}")
        sys.exit()
        
    if 'sub_dataset_paths' in globals() and len(sub_dataset_paths) != 0:
        for sub_dataset_path in sub_dataset_paths:
            if not (Path(sub_dataset_path).exists()):
                print(f"Sub-dataset path does not exist: {sub_dataset_path}")
                sys.exit()
        for sub_dataset_path in sub_dataset_paths:
            if dataset_name == "genimage":
                idx = sub_dataset_paths.index(sub_dataset_path)
                sub_dataset_name = sub_dataset_names[idx]
                preprocess_genimage(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "Chameleon":
                preprocess_chameleon(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "AIGCDetectionBenchMark":
                idx = sub_dataset_paths.index(sub_dataset_path)
                sub_dataset_name = sub_dataset_names[idx]
                preprocess_aigcdetectionbenchmark(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "FantasticReality":
                preprocess_fantasticreality(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "CASIA_v2":
                preprocess_casia_v2(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "Columbia":
                preprocess_columbia(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "COVERAGE":
                preprocess_coverage(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "CocoGlide":
                preprocess_cocoglide(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "NC16":
                preprocess_nc16(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "IMD2020":
                preprocess_imd2020(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "CoMoFoD":
                preprocess_comofod(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "GRIP":
                preprocess_grip(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "Carvalho":
                preprocess_carvalho(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "ForenSynths":
                preprocess_forensynths(sub_dataset_path)
            elif dataset_name == "WildRF":
                preprocess_wildrf(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "SocialRF":
                preprocess_socialrf(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "CommunityAI":
                preprocess_communityai(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "patch_size_multi_grid_dataaug":
                preprocess_patch_size_multi_grid_dataaug(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "patch_size_multi_grid_dataaug_5000":
                preprocess_patch_size_multi_grid_dataaug(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "ablation_study_dataset_n2":
                preprocess_ablation_study_dataset_n2(sub_dataset_path, sub_dataset_name)
            elif dataset_name == "ablation_study_dataset_n4":
                preprocess_ablation_study_dataset_n4(sub_dataset_path, sub_dataset_name)
    else:
        print("No sub-dataset paths found or sub-dataset paths are empty.")
        sys.exit()
    print("Preprocessing completed successfully.")