import os
import sys
current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

from metrics.registry import DETECTOR

from .pe_clip_freeze_large336_adapter_dual_head_detector import PECLIPFreezeLarge336AdapterDualHeadDetector
