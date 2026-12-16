"""Evaluation: how good is the model, and where does it go wrong?

For a fine-grained task like this, the overall accuracy is only half the story.
The useful question is WHICH aircraft get mixed up. (Probably close relatives
like 737-800 vs 737-900, which differ by a fuselage stretch.)
"""

from fastai.vision.all import ClassificationInterpretation, Learner


def accuracy_report(learn: Learner) -> float:
    """Return validation accuracy as a number between 0 and 1."""
    # learn.validate() returns [loss, metric1, metric2, ...]. Our only metric is accuracy.
    loss, acc = learn.validate()
    print(f"Validation loss: {loss:.4f}   accuracy: {acc:.2%}")
    return float(acc)


def confusion_report(learn: Learner, top_n: int = 15):
    """Print the most-confused pairs and return the Interpretation object.

    From the returned object you can also call, in a notebook:
        interp.plot_top_losses(9)      # images the model was most confidently wrong about
        interp.plot_confusion_matrix() # 100x100, so big, but sometimes revealing
    """
    interp = ClassificationInterpretation.from_learner(learn)
    print(f"Top {top_n} confusions (actual, predicted, count):")
    for actual, predicted, count in interp.most_confused()[:top_n]:
        print(f"  {actual:>20}  ->  {predicted:<20} x{count}")
    return interp
