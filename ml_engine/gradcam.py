import base64
import cv2
import numpy as np
import tensorflow as tf


class GradCAMExplainer:
    def __init__(self, model: tf.keras.Model, target_layer_name: str = "last_conv_layer"):
        self.model = model
        self.target_layer_name = self._resolve_conv_layer(model, target_layer_name)
        self.grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(self.target_layer_name).output, model.output],
        )

    def _resolve_conv_layer(self, model: tf.keras.Model, preferred: str) -> str:
        layer_names = [layer.name for layer in model.layers]
        if preferred in layer_names:
            return preferred
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name
        raise ValueError("No Conv2D layer found in model for Grad-CAM.")

    def generate_overlay(
        self,
        tensor_28x28x1: np.ndarray,
        class_idx: int,
        upscale_size=(224, 224),
        alpha: float = 0.55,
    ) -> dict:
        img_batch = tf.cast(np.expand_dims(tensor_28x28x1, axis=0), tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_batch, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            loss = predictions[:, class_idx]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()

        heatmap_resized = cv2.resize(heatmap_np, upscale_size, interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        base_gray = np.uint8(np.clip(tensor_28x28x1[:, :, 0] * 255.0, 0, 255))
        base_upscaled = cv2.resize(base_gray, upscale_size, interpolation=cv2.INTER_NEAREST)
        base_rgb = cv2.cvtColor(base_upscaled, cv2.COLOR_GRAY2RGB)

        overlay_rgb = cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".png", overlay_bgr)
        overlay_b64 = "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")

        return {
            "heatmap_rgb": heatmap_rgb,
            "overlay_rgb": overlay_rgb,
            "overlay_base64": overlay_b64,
        }
