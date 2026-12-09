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

class ForgeryAdapter(nn.Module):
    """
    Applied to the CLS token before each block listed in `adapter_layer` (PASMix: blocks 0, 1, 2).
    Input:  (B, 1, 1024) or (B, 1024)
    Output: same shape as input (residual is added outside)
    """
    def __init__(self, dim=1024, reduction=16):
        super().__init__()
        bottleneck = dim // reduction  # 64
        self.down = nn.Linear(dim, bottleneck)
        self.act  = nn.GELU()
        self.up   = nn.Linear(bottleneck, dim)
        # Init: adapter starts as near-zero (identity residual)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        # x: (B, 1024) or (B, 1, 1024)
        return self.up(self.act(self.down(x)))


@DETECTOR.register_module(module_name='pe_clip_large_336_freeze_adapter_dual_head')
class PECLIPFreezeLarge336AdapterDualHeadDetector(AbstractDetector):
    """Frozen open_clip vision encoder with a trainable linear classification head."""

    MODEL_NAME = 'hf-hub:timm/PE-Core-L-14-336'
    HIDDEN_DIM = 1024

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = self.build_backbone(config)

        # Parse adapter layers - default (if unset) is [20, 21, 22, 23]; PASMix config uses [0, 1, 2]
        self.adapter_layers = self._parse_adapter_layers(
            config.get('adapter_layer', [20, 21, 22, 23])
        )
        
        # Create adapter modules for each layer
        self.forgery_adapters = nn.ModuleDict(
            {
                str(layer_idx): ForgeryAdapter(
                    dim=self.hidden_dim,
                    reduction=int(config.get('adapter_reduction', 16)),
                )
                for layer_idx in self.adapter_layers
            }
        )
        
        # Register forward pre-hooks to apply adapters to CLS tokens
        self._hook_handles = []
        self._register_adapter_hooks()

        self.head = nn.Linear(self.hidden_dim, 2)
        self.ratio_head = nn.Linear(self.hidden_dim, 1)
        self.loss_func = self.build_loss(config)
        self.ratio_loss_fn = nn.SmoothL1Loss()
        self.ratio_loss_weight = float(config.get('ratio_loss_weight', 1.0))

    def _parse_adapter_layers(self, layer_cfg):
        if isinstance(layer_cfg, int):
            return [int(layer_cfg)]
        if isinstance(layer_cfg, str):
            cleaned = layer_cfg.strip()
            if not cleaned:
                return []
            return [int(token.strip()) for token in cleaned.split(',') if token.strip()]
        if isinstance(layer_cfg, (list, tuple)):
            return [int(v) for v in layer_cfg]
        raise ValueError(f'Unsupported adapter_layer type: {type(layer_cfg)}')

    def _tokens_to_bld(self, tokens):
        # open_clip vision transformer blocks typically use (L, B, D).
        if tokens.dim() != 3:
            return tokens, None
        if tokens.shape[0] > tokens.shape[1]:
            return tokens.permute(1, 0, 2), 'lbd'
        return tokens, 'bld'

    def _tokens_from_bld(self, tokens_bld, layout):
        if layout == 'lbd':
            return tokens_bld.permute(1, 0, 2)
        return tokens_bld

    def _make_adapter_pre_hook(self, layer_idx):
        def hook(module, inputs):
            """
            Apply forgery adapter to CLS token before block processing.
            
            Adapter modifies only the CLS token (index 0) with residual connection.
            Input tokens: (B, L, D) or (L, B, D) depending on model format.
            """
            if not inputs:
                return inputs
            
            tokens = inputs[0]
            if not torch.is_tensor(tokens) or tokens.dim() != 3:
                return inputs

            # Convert to (B, L, D) format if needed
            tokens_bld, layout = self._tokens_to_bld(tokens)
            
            # Extract and adapt CLS token (first position)
            cls_token = tokens_bld[:, 0, :]
            cls_delta = self.forgery_adapters[str(layer_idx)](cls_token)

            # Apply residual: updated CLS = original CLS + adapter output
            tokens_bld = tokens_bld.clone()
            tokens_bld[:, 0, :] = tokens_bld[:, 0, :] + cls_delta
            
            # Convert back to original format if needed
            updated_tokens = self._tokens_from_bld(tokens_bld, layout)

            if len(inputs) == 1:
                return (updated_tokens,)
            return (updated_tokens,) + tuple(inputs[1:])

        return hook

    def _register_adapter_hooks(self):
        if not self.adapter_layers:
            return

        # PE-CLIP uses trunk.blocks structure (Eva model)
        # Access blocks from trunk (not transformer.resblocks)
        blocks = self.backbone.trunk.blocks
        max_idx = len(blocks) - 1
        
        for layer_idx in self.adapter_layers:
            if layer_idx < 0 or layer_idx > max_idx:
                raise ValueError(f'adapter_layer {layer_idx} is out of range [0, {max_idx}]')

            # Register pre-hook to apply adapter to CLS token at the specified layer
            handle = blocks[layer_idx].register_forward_pre_hook(self._make_adapter_pre_hook(layer_idx))
            self._hook_handles.append(handle)

    def build_backbone(self, config):
        cache_dir = config.get('cache_dir', None) if config else None

        model_kwargs = {}
        if cache_dir:
            model_kwargs['cache_dir'] = cache_dir

        model, _, _ = open_clip.create_model_and_transforms(self.MODEL_NAME, **model_kwargs)
        vision_encoder = model.visual

        self.hidden_dim = self.HIDDEN_DIM

        for param in vision_encoder.parameters():
            param.requires_grad = False
        vision_encoder.eval()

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
        cls_loss = self.loss_func(pred, label)

        overall_loss = cls_loss
        ratio_loss = torch.zeros((), device=pred.device)

        if 'fake_ratio_label' in data_dict:
            ratio_target = data_dict['fake_ratio_label'].float().to(pred.device)
            ratio_pred = pred_dict['fake_ratio']
            ratio_loss = self.ratio_loss_fn(ratio_pred, ratio_target)
            overall_loss = cls_loss + self.ratio_loss_weight * ratio_loss

        return {
            'overall': overall_loss,
            'cls_loss': cls_loss,
            'ratio_loss': ratio_loss,
        }

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
        metric_batch_dict = {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}

        if 'fake_ratio_label' in data_dict:
            ratio_target = data_dict['fake_ratio_label'].float().detach()
            ratio_pred = pred_dict['fake_ratio'].detach()
            metric_batch_dict['ratio_mae'] = torch.abs(ratio_pred - ratio_target).mean().item()

        return metric_batch_dict

    def forward(self, data_dict: dict, inference=False) -> dict:
        features = self.features(data_dict)
        pred = self.classifier(features)
        ratio_pred = torch.sigmoid(self.ratio_head(features)).squeeze(-1)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'fake_ratio': ratio_pred, 'feat': features}

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.forgery_adapters.train(mode)
        self.head.train(mode)
        self.ratio_head.train(mode)
        return self