"""Export: convert the trained model so it can run on an Android phone.

NOT IMPLEMENTED YET. This file is a placeholder with the plan.

The rough route:
    fastai Learner
      -> learn.model (a plain PyTorch nn.Module)
      -> ONNX file (a framework-neutral model format)   [torch.onnx.export]
      -> LiteRT model (.tflite)                          [Google's on-device runtime,
                                                          formerly "TensorFlow Lite"]
      -> loaded by the Android app

Things we'll need to sort out when we get here:
  * Pick a phone-sized backbone (e.g. MobileNetV3 / EfficientNet-B0 class) and
    train it too, since convnext_tiny may be slow on a phone.
  * The app must preprocess camera frames EXACTLY like training did
    (resize, normalize with ImageNet mean/std). Mismatches here are the #1 cause
    of "works in the notebook, fails in the app".
  * Save the list of class names (learn.dls.vocab) alongside the model so the
    app can turn output index 37 into "A320".
  * Check the exported model gives the same predictions as the original.
"""


def export_onnx(learn, path):
    """(Later) Export learn.model to an ONNX file."""
    raise NotImplementedError("Coming at the export stage of the project.")


def save_labels(learn, path):
    """(Later) Write learn.dls.vocab, one class name per line, for the app."""
    raise NotImplementedError("Coming at the export stage of the project.")
