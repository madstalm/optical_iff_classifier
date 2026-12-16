"""The `aircraft` package: FGVC-Aircraft variant classifier.

This file marks the folder as a Python package. The modules are:

    aircraft.config    - paths (laptop vs Kaggle) + loading YAML settings
    aircraft.data      - dataset download + fastai DataLoaders
    aircraft.train     - build the model (Learner) and train it
    aircraft.evaluate  - accuracy and most-confused classes
    aircraft.export    - converts the trained model for the Android app
"""

__version__ = "0.1.0"
