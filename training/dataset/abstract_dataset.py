# author: Younghun Kim
# email: younghun1664@kaist.ac.kr
# date: 2025-08-08
# description: Abstract Base Class for all types of AIGC datasets.

import os
import json
import yaml
import random
import re
import uuid
import cv2

import numpy as np
import albumentations as A
from .albu import IsotropicResize
from copy import deepcopy
from PIL import Image

import torch
from torch.utils import data
from torchvision import transforms as T

from .pasmix_augmentation import PASMixAugmentation


class AbstractBaseDataset(data.Dataset):
    """
    Abstract base class for AIGC datasets.
    This class defines the basic structure and methods that all AIGC datasets should implement.
    """

    def __init__(self, config=None, mode='train'):
        """
        Initialize the dataset with a root directory and optional transformations.

        Args:
            root (str): The root directory where the dataset is stored.
            transform (callable, optional): A function/transform to apply to the data.
        """
        self.config = config
        self.mode = mode
        self.image_list = []
        self.label_list = []
        self.domain_list = []
        
        if mode == 'train':
            dataset_list = config['train_dataset']
            image_list, label_list = [], []
            domain_list = []
            max_real_samples = int(config.get('max_real_samples_per_dataset_train', 200000))
            max_fake_samples = int(config.get('max_fake_samples_per_dataset_train', 200000))
            for one_data in dataset_list:
                tmp_image, tmp_label = self.collect_img_and_label_for_one_dataset(one_data)
                tmp_image, tmp_label = self._limit_train_samples_per_class(
                    tmp_image,
                    tmp_label,
                    max_real_samples,
                    max_fake_samples,
                )
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
                domain_list.extend([self._resolve_dataset_domain(one_data)] * len(tmp_image))
        elif mode == 'test':
            one_data = config['test_dataset']
            image_list, label_list = self.collect_img_and_label_for_one_dataset(one_data)
            domain_list = [self._resolve_dataset_domain(one_data)] * len(image_list)
        else:
            raise ValueError(f"Mode {mode} is not supported. Use 'train' or 'test'.")
        
        assert len(image_list)!=0 and len(label_list)!=0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list
        self.domain_list = domain_list
        self._path_to_domain = {
            path: domain
            for path, domain in zip(self.image_list, self.domain_list)
            if isinstance(path, str)
        }

        # Train-only auxiliary label for patch_size_multi_grid_dataaug fake samples.
        self.use_fake_count_label = (
            mode == 'train'
            and isinstance(config.get('train_dataset', []), list)
            and 'patch_size_multi_grid_dataaug' in config.get('train_dataset', [])
        )

        self.pasmix_parameter = dict(config.get('pasmix_parameter', {}))
        self.image_perturbation_parameter = dict(config.get('image_perturbation_parameter', {}))
        self.mask_generator_parameter = dict(config.get('mask_generator_parameter', {}))
        self.image_shuffle_parameter = dict(config.get('image_shuffle_parameter', {}))
        self.use_pasmix = (
            mode == 'train'
            and bool(
                self.pasmix_parameter.get('enable', config.get('use_pasmix', False))
                or config.get('pasmix_on', False)
                or config.get('use_PASMix', False)
            )
        )
        self.use_fake_ratio_label = (
            mode == 'train'
            and bool(config.get('use_fake_ratio_label', False) or self.use_pasmix)
        )

        self.pasmix_prob = float(self.pasmix_parameter.get('prob', config.get('pasmix_prob', 0.5)))

        # Keep raw patch size config. When set to 0, PASMixAugmentation resolves
        # a new valid divisor dynamically per sample.
        self.pasmix_patch_size = int(self.pasmix_parameter.get('patch_size', 14))
        self.pasmix_save_debug_images = bool(
            self.pasmix_parameter.get('save_debug_images', False)
        )
        self.pasmix_save_debug_max = int(
            self.pasmix_parameter.get('save_debug_max', 100)
        )
        self.pasmix_save_debug_dir = str(
            self.pasmix_parameter.get('save_debug_dir', './results/pasmix_preview')
        )
        self._pasmix_saved_count = 0

        if self.pasmix_save_debug_images and self.mode == 'train':
            os.makedirs(self.pasmix_save_debug_dir, exist_ok=True)

        if self.use_pasmix:
            self.use_fake_count_label = False

        self.pasmix_aug = None
        if self.use_pasmix:
            self.pasmix_aug = PASMixAugmentation(
                image_paths=self.image_list,
                labels=self.label_list,
                load_image_fn=self.load_rgb,
                resolution=self.config['resolution'],
                pasmix_parameter=self.pasmix_parameter,
                image_perturbation_parameter=self.image_perturbation_parameter,
                mask_generator_parameter=self.mask_generator_parameter,
                image_shuffle_parameter=self.image_shuffle_parameter,
            )
        
        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list,
            'domain': self.domain_list,
        }

        # Enable domain-aware crop policy only when explicitly requested in config.
        self.use_domain_crop = bool(self.config.get('crop', False))

        self.use_data_augmentation = bool(mode == 'train' and self.config.get('use_data_augmentation', False))
        self.transform = self.init_data_aug_method() if self.use_data_augmentation else None

    def _resolve_pasmix_patch_size(self, patch_size):
        if patch_size > 0:
            return patch_size

        max_patch_size = max(1, self.config['resolution'] // 2)
        candidates = [size for size in range(2, max_patch_size + 1) if self.config['resolution'] % size == 0]
        if not candidates:
            raise ValueError(
                f"resolution({self.config['resolution']}) does not have any divisors from 2 up to resolution/2."
            )

        return random.choice(candidates)

    def _extract_fake_count_label(self, image_path, label):
        """Extract fake count (1~4) from file path like .../fake_3/... for fake images."""
        if int(label) != 1:
            return 0

        normalized = str(image_path).replace('\\', '/')
        match = re.search(r'fake_([1-4])', normalized)
        if match:
            return int(match.group(1))

        return 0

    def _limit_train_samples_per_class(self, image_paths, labels, max_real_samples, max_fake_samples):
        """Limit train samples per dataset by class label (real=0, fake=1)."""
        if max_real_samples <= 0 and max_fake_samples <= 0:
            return image_paths, labels

        selected_images = []
        selected_labels = []
        real_count = 0
        fake_count = 0

        for image_path, label in zip(image_paths, labels):
            label_int = int(label)
            if label_int == 0:
                if max_real_samples > 0 and real_count >= max_real_samples:
                    continue
                real_count += 1
            elif label_int == 1:
                if max_fake_samples > 0 and fake_count >= max_fake_samples:
                    continue
                fake_count += 1

            selected_images.append(image_path)
            selected_labels.append(label)

        return selected_images, selected_labels

        
    def init_data_aug_method(self):
        trans = A.Compose([           
            A.HorizontalFlip(p=self.config['data_aug']['flip_prob']),
            A.Rotate(limit=self.config['data_aug']['rotate_limit'], p=self.config['data_aug']['rotate_prob']),
            A.GaussianBlur(blur_limit=self.config['data_aug']['blur_limit'], p=self.config['data_aug']['blur_prob']),
            IsotropicResize(
                max_side=self.config['resolution'],
                interpolation_down=cv2.INTER_AREA,
                interpolation_up=cv2.INTER_CUBIC,
                p=1.0,
            ),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=self.config['data_aug']['brightness_limit'],
                    contrast_limit=self.config['data_aug']['contrast_limit'],
                    p=1.0,
                ),
                A.FancyPCA(p=1.0),
                A.HueSaturationValue(p=1.0)
            ], p=0.5),
            A.ImageCompression(quality_lower=self.config['data_aug']['quality_lower'], quality_upper=self.config['data_aug']['quality_upper'], p=0.5)
        ], 
            keypoint_params=None
        )
        return trans
    
    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        label_list = []
        image_path_list = []
        
        if not os.path.exists(self.config['dataset_json_folder']):
            raise FileNotFoundError(f"Dataset JSON folder {self.config['dataset_json_folder']} does not exist.")
        
        try:
            with open(os.path.join(self.config['dataset_json_folder'], dataset_name + '.json'), 'r') as f:
                dataset_info = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Error loading dataset JSON file: {e}")
        
        for label in dataset_info[dataset_name]:
            image_paths = dataset_info[dataset_name][label][self.mode]
            label_value = self.config['label_dict'][label] 

            image_path_list.extend(image_paths)
            label_list.extend([label_value]*len(image_paths))
            
        
        shuffled = list(zip(label_list, image_path_list))
        random.shuffle(shuffled)
        label_list, image_path_list = zip(*shuffled)
        
        return image_path_list, label_list

    def _resolve_dataset_domain(self, dataset_name: str):
        if dataset_name in self.config.get('AIGI', []):
            return 'AIGI'
        if dataset_name in self.config.get('IMDL', []):
            return 'IMDL'
        if dataset_name in self.config.get('Deepfake', []):
            return 'Deepfake'
        return 'OTHER'

    def _random_crop(self, image, size):
        height, width = image.shape[:2]
        if height < size or width < size:
            return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)
        top = random.randint(0, max(0, height - size))
        left = random.randint(0, max(0, width - size))
        return image[top:top + size, left:left + size]

    def _center_crop(self, image, size):
        height, width = image.shape[:2]
        if height < size or width < size:
            return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)
        top = max(0, (height - size) // 2)
        left = max(0, (width - size) // 2)
        return image[top:top + size, left:left + size]
    
    def load_rgb(self, file_path, dataset_domain=None):
        size = self.config['resolution']
        if not file_path[0] == ".":
            file_path = os.path.join(self.config['rgb_dir'], file_path)
        assert os.path.exists(file_path), f"{file_path} does not exist"
        img = cv2.imread(file_path)
        if img is None:
            raise ValueError('Loaded image is None: {}'.format(file_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        domain = dataset_domain
        if domain is None:
            domain = self._path_to_domain.get(file_path)
            if domain is None:
                relative_path = os.path.relpath(file_path, self.config['rgb_dir'])
                domain = self._path_to_domain.get(relative_path, 'OTHER')

        if self.use_domain_crop and domain == 'AIGI':
            if self.mode == 'train':
                img = self._random_crop(img, size)
            else:
                img = self._center_crop(img, size)
        else:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)

        return Image.fromarray(np.array(img, dtype=np.uint8))            
    
    def to_tensor(self, img):
        """
        Convert an image to a PyTorch tensor.
        """
        return T.ToTensor()(img)
    
    def normalize(self, img):
        """
        Normalize an image.
        """
        mean = self.config['mean']
        std = self.config['std']
        normalize = T.Normalize(mean=mean, std=std)
        return normalize(img)
    
    def data_aug(self, img, augmentation_seed=None):
        if self.transform is None:
            return img

        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)
        
        kwarg = {'image': img}
        
        transformed = self.transform(**kwarg)
        
        augmented_img = transformed['image']
        
        if augmentation_seed is not None:
            random.seed()
            np.random.seed()
            
        return augmented_img

    def _make_empty_patch_label(self):
        if not self.use_pasmix:
            return None
        if self.pasmix_patch_size > 0:
            grid_size = self.config['resolution'] // self.pasmix_patch_size
        else:
            # Dynamic patch size mode: use a minimal placeholder map.
            grid_size = 1
        return torch.full((grid_size, grid_size), -1, dtype=torch.long)

    def _make_empty_patch_domain_label(self):
        if not self.use_pasmix:
            return None
        if self.pasmix_patch_size > 0:
            grid_size = self.config['resolution'] // self.pasmix_patch_size
        else:
            # Dynamic patch size mode: use a minimal placeholder map.
            grid_size = 1
        return torch.full((grid_size, grid_size), -1, dtype=torch.long)

    def _make_empty_source_domain_label(self):
        if not self.use_pasmix:
            return None
        return torch.full((4,), -1, dtype=torch.long)

    def _maybe_apply_pasmix(self):
        if not self.use_pasmix or self.pasmix_aug is None:
            return None
        if random.random() > self.pasmix_prob:
            return None
        sample = self.pasmix_aug()
        image = sample.image
        patch_label = torch.from_numpy(sample.patch_label.astype(np.int64))
        patch_domain_label = torch.from_numpy(sample.patch_domain_label.astype(np.int64))
        source_domain_label = torch.from_numpy(sample.source_domain_label.astype(np.int64))
        self._save_pasmix_debug_sample(
            image=image,
            patch_label=sample.patch_label,
            patch_domain_label=sample.patch_domain_label,
            fake_ratio_label=float(sample.fake_ratio_label),
        )
        return image, int(sample.label), patch_label, patch_domain_label, source_domain_label, float(sample.fake_ratio_label)

    def _save_pasmix_debug_sample(self, image, patch_label, patch_domain_label, fake_ratio_label):
        if not self.pasmix_save_debug_images:
            return
        if self._pasmix_saved_count >= self.pasmix_save_debug_max:
            return

        save_index = self._pasmix_saved_count
        self._pasmix_saved_count += 1

        unique_tag = uuid.uuid4().hex[:8]
        ratio_tag = f"{float(fake_ratio_label):.3f}"
        image_name = f"pasmix_{save_index:05d}_{unique_tag}_ratio_{ratio_tag}.png"
        image_path = os.path.join(self.pasmix_save_debug_dir, image_name)

        image_bgr = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, image_bgr)

        patch_label_np = np.array(patch_label, dtype=np.int64)
        max_class = int(max(1, patch_label_np.max()))
        mask_vis = np.clip((patch_label_np.astype(np.float32) / max_class) * 255.0, 0, 255).astype(np.uint8)

        mask_vis = cv2.resize(
            mask_vis,
            (self.config['resolution'], self.config['resolution']),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_name = f"pasmix_{save_index:05d}_{unique_tag}_ratio_{ratio_tag}_patch_label.png"
        mask_path = os.path.join(self.pasmix_save_debug_dir, mask_name)
        cv2.imwrite(mask_path, mask_vis)

        domain_label_np = np.array(patch_domain_label, dtype=np.int64)
        domain_vis = np.clip(domain_label_np, 0, 1).astype(np.uint8) * 255
        domain_vis = cv2.resize(
            domain_vis,
            (self.config['resolution'], self.config['resolution']),
            interpolation=cv2.INTER_NEAREST,
        )
        domain_name = f"pasmix_{save_index:05d}_{unique_tag}_ratio_{ratio_tag}_patch_domain.png"
        domain_path = os.path.join(self.pasmix_save_debug_dir, domain_name)
        cv2.imwrite(domain_path, domain_vis)

    def __len__(self):
        assert len(self.image_list) == len(self.label_list), 'Number of images and labels are not equal'
        return len(self.image_list)

    def __getitem__(self, idx, no_norm=False):
        """
        Retrieve a sample from the dataset at the specified index.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            Sample from the dataset.
        """
        image_paths = self.data_dict['image'][idx]
        label = self.data_dict['label'][idx]
        dataset_domain = self.data_dict['domain'][idx]

        if self.mode == 'train' and self.use_pasmix:
            pasmix_sample = self._maybe_apply_pasmix()
            if pasmix_sample is not None:
                image_trans, label, patch_label, patch_domain_label, source_domain_label, fake_ratio_label = pasmix_sample
                if not no_norm:
                    image_trans = self.normalize(self.to_tensor(image_trans))
                else:
                    image_trans = image_trans
                return image_trans, label, patch_label, patch_domain_label, source_domain_label, fake_ratio_label
        
        if not isinstance(image_paths, list):
            image_paths = [image_paths]
            
        image_tensors = []
        
        for image_path in image_paths:
            try:
                image = self.load_rgb(image_path, dataset_domain=dataset_domain)
            except Exception as e:
                print(f"Error loading image at index {idx}: {e}")
                return self.__getitem__(0)
            image = np.array(image)
            
            if self.use_data_augmentation:
                image_trans = self.data_aug(image)
            else:
                image_trans = deepcopy(image)
            
            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))

            image_tensors.append(image_trans)
        
        image_tensors = image_tensors[0]

        if self.use_pasmix:
            patch_label = self._make_empty_patch_label()
            patch_domain_label = self._make_empty_patch_domain_label()
            source_domain_label = self._make_empty_source_domain_label()
            fake_ratio_label = float(label)
            return image_tensors, label, patch_label, patch_domain_label, source_domain_label, fake_ratio_label

        if self.use_fake_count_label:
            fake_count_label = self._extract_fake_count_label(image_paths[0], label)
            return image_tensors, label, fake_count_label

        if self.use_fake_ratio_label:
            fake_ratio_label = float(label)
            return image_tensors, label, fake_ratio_label

        return image_tensors, label

    @staticmethod
    def collate_fn(batch):
        """
        Collate a batch of data points.

        Args:
            batch (list): A list of tuples containing the image tensor, the label tensor,
                        the landmark tensor, and the mask tensor.

        Returns:
            A tuple containing the image tensor, the label tensor, the landmark tensor,
            and the mask tensor.
        """
        # Separate the image, label, landmark, and mask tensors
        if len(batch[0]) == 6:
            images, labels, patch_labels, patch_domain_labels, source_domain_labels, fake_ratio_labels = zip(*batch)
            fake_count_labels = None
        elif len(batch[0]) == 5:
            images, labels, patch_labels, patch_domain_labels, source_domain_labels = zip(*batch)
            fake_count_labels = None
            fake_ratio_labels = None
        elif len(batch[0]) == 3:
            images, labels, third_values = zip(*batch)
            if isinstance(third_values[0], torch.Tensor) and third_values[0].ndim == 2:
                fake_count_labels = None
                patch_labels = third_values
                patch_domain_labels = None
                source_domain_labels = None
                fake_ratio_labels = None
            elif all(isinstance(v, (float, np.floating)) for v in third_values):
                fake_count_labels = None
                fake_ratio_labels = third_values
                patch_labels = None
                patch_domain_labels = None
                source_domain_labels = None
            else:
                fake_count_labels = third_values
                fake_ratio_labels = None
                patch_labels = None
                patch_domain_labels = None
                source_domain_labels = None
        else:
            images, labels = zip(*batch)
            fake_count_labels = None
            fake_ratio_labels = None
            patch_labels = None
            patch_domain_labels = None
            source_domain_labels = None
        
        # Stack the image, label, landmark, and mask tensors
        images = torch.stack(images, dim=0)
        labels = torch.LongTensor(labels)

        def _stack_2d_with_pad(tensors, pad_value=-1):
            if tensors is None:
                return None
            max_h = max(t.shape[0] for t in tensors)
            max_w = max(t.shape[1] for t in tensors)
            padded = []
            for t in tensors:
                out = torch.full((max_h, max_w), pad_value, dtype=t.dtype)
                out[: t.shape[0], : t.shape[1]] = t
                padded.append(out)
            return torch.stack(padded, dim=0)
        
        # Create a dictionary of the tensors
        data_dict = {}
        data_dict['image'] = images
        data_dict['label'] = labels
        if fake_count_labels is not None:
            data_dict['fake_count_label'] = torch.LongTensor(fake_count_labels)
        if fake_ratio_labels is not None:
            data_dict['fake_ratio_label'] = torch.FloatTensor(fake_ratio_labels)
        if patch_labels is not None:
            data_dict['pasmix_patch_label'] = _stack_2d_with_pad(patch_labels, pad_value=-1)
        if patch_domain_labels is not None:
            data_dict['pasmix_patch_domain_label'] = _stack_2d_with_pad(patch_domain_labels, pad_value=-1)
        if source_domain_labels is not None:
            data_dict['pasmix_source_domain_label'] = torch.stack(source_domain_labels, dim=0)
        return data_dict

if __name__ == "__main__":
    with open("./training/config/detector/pasmix.yaml", 'r') as f:
        config = yaml.safe_load(f)
    with open("./training/config/train_config.yaml", 'r') as f:
        train_config = yaml.safe_load(f)
    
    config.update(train_config)
    
    train_set = AIGCAbstractBaseDataset(config=config, mode='train')
    
    train_data_loader = \
        torch.utils.data.DataLoader(
            dataset=train_set,
            batch_size=config['train_batchSize'],
            shuffle=True, 
            num_workers=0,
            collate_fn=train_set.collate_fn,
        )
    from tqdm import tqdm
    for iteration, batch in enumerate(tqdm(train_data_loader)):
        # Here you can process the batch
        # For example, print the shape of the images and labels
        image = batch['image']
        labels = batch['label']
        print(f"Batch {iteration}: Images shape: {image.shape}, Labels shape: {labels.shape}")
        
        # Break after one iteration for demonstration purposes
        if iteration == 0:
            break