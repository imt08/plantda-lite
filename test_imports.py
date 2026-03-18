"""Test script to verify all imports work correctly."""
import sys
sys.path.insert(0, '.')

from src import config
from src.models import get_model
from src.augmentations import CutMixCollate, TestTimeAugmentation, TrainAugmentation
from src.utils import AverageMeter, EarlyStopping, TrainingLogger
print('All imports successful!')

# Test model creation
model = get_model('mobilenetv3_small', num_classes=38, pretrained=False)
print(f'MobileNetV3-Small params: {sum(p.numel() for p in model.parameters()):,}')

model = get_model('shufflenetv2', num_classes=38, pretrained=False)
print(f'ShuffleNetV2 params: {sum(p.numel() for p in model.parameters()):,}')

model = get_model('ghostnet', num_classes=38, pretrained=False)
print(f'GhostNet params: {sum(p.numel() for p in model.parameters()):,}')

print('\nAll tests passed!')
