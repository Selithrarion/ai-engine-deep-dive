import onnxruntime
import numpy as np
from PIL import Image

def preprocess(image_path):
    img = Image.open(image_path).convert('RGB')
    print(f"[PYTHON] 1. Loaded image: {img.size}")

    img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)
    print(f"[PYTHON] 2. Resized image: {img_resized.size}")

    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    print(f"[PYTHON] 3. To float array (HWC): shape={img_array.shape}, min={img_array.min():.3f}, max={img_array.max():.3f}, mean={img_array.mean():.3f}")

    img_chw = img_array.transpose(2, 0, 1)
    print(f"[PYTHON] 4. Transposed (CHW): shape={img_chw.shape}, min={img_chw.min():.3f}, max={img_chw.max():.3f}, mean={img_chw.mean():.3f}")

    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img_normalized = (img_chw - mean) / std
    print(f"[PYTHON] 5. Normalized (CHW): shape={img_normalized.shape}, min={img_normalized.min():.3f}, max={img_normalized.max():.3f}, mean={img_normalized.mean():.3f}")

    img_batch = np.expand_dims(img_normalized, axis=0).astype(np.float32)
    print(f"[PYTHON] 6. Batched (NCHW): shape={img_batch.shape}, min={img_batch.min():.3f}, max={img_batch.max():.3f}, mean={img_batch.mean():.3f}")

    return img_batch

image_path = "cat_224x224.png"
model_path = "vit_base_patch16_224.augreg2_in21k_ft_in1k-ONNX___model_fp16.onnx"

input_tensor = preprocess(image_path)

sess_options = onnxruntime.SessionOptions()
sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL

session = onnxruntime.InferenceSession(model_path, sess_options=sess_options)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

result = session.run([output_name], {input_name: input_tensor})
prediction_id = np.argmax(result[0])

print(f"\n[PYTHON] Prediction ID: {prediction_id}")