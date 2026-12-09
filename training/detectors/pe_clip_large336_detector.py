'''
# author:
'''

from importlib import import_module

torch = import_module('torch')
nn = import_module('torch.nn')
open_clip = import_module('open_clip')

from metrics.base_metrics_class import calculate_metrics_for_train

from .base_detector import AbstractDetector
from detectors import DETECTOR
from loss import LOSSFUNC


@DETECTOR.register_module(module_name='pe_clip_large_336')
class PECLIPLarge336Detector(AbstractDetector):
    """Trainable open_clip vision encoder with a trainable linear classification head."""

    MODEL_NAME = 'hf-hub:timm/PE-Core-L-14-336'
    HIDDEN_DIM = 1024

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = self.build_backbone(config)
        self.head = nn.Linear(self.hidden_dim, 2)
        self.loss_func = self.build_loss(config)

    def build_backbone(self, config):
        cache_dir = config.get('cache_dir', None) if config else None

        model_kwargs = {}
        if cache_dir:
            model_kwargs['cache_dir'] = cache_dir

        model, _, _ = open_clip.create_model_and_transforms(self.MODEL_NAME, **model_kwargs)
        vision_encoder = model.visual

        self.hidden_dim = self.HIDDEN_DIM

        return vision_encoder

    def build_loss(self, config):
        loss_class = LOSSFUNC[config['loss_func']]
        return loss_class()

    def features(self, data_dict: dict):
        image = data_dict['image']
        feat = self.backbone(image)
        return feat

    def classifier(self, features):
        return self.head(features)

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        return {'overall': loss}

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
        return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}

    def forward(self, data_dict: dict, inference=False) -> dict:
        features = self.features(data_dict)
        pred = self.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': features}
