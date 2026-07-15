import torch
import unittest
from gradcam_engine import generate_gradcam
from train_py import DEVICE, build_model, clahe_preprocess
from PIL import Image
import numpy as np

class TestPneumoScan(unittest.TestCase):
    
    def setUp(self):
        # Unit tests must not download ImageNet weights.
        self.model = build_model(num_classes=2, pretrained=False).eval()
        self.dummy_img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))

    def test_model_output_shape(self):
        """Test if model returns logits of shape [batch, 2]"""
        dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)
        output = self.model(dummy_input)
        self.assertEqual(output.shape, (1, 2))

    def test_clahe_output(self):
        """Test if CLAHE preprocessing returns a 3-channel RGB image"""
        processed = clahe_preprocess(self.dummy_img)
        self.assertEqual(processed.mode, "RGB")
        self.assertEqual(np.array(processed).shape[-1], 3)

    def test_gradcam_execution(self):
        """Test if Grad-CAM engine runs without crashing and returns an image"""
        dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)
        target_layer = "features.denseblock4.denselayer16.conv2"
        try:
            heatmap = generate_gradcam(self.model, dummy_input, self.dummy_img, target_layer)
            self.assertIsInstance(heatmap, Image.Image)
        except Exception as e:
            self.fail(f"Grad-CAM failed with error: {e}")

if __name__ == "__main__":
    unittest.main()
