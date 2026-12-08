"""Run ECG-Image-Kit with NumPy 2 / OpenCV 5 / Python 3.13 and without TensorFlow.

Usage:  python eik_launcher.py <generator_dir> <arguments for gen_ecg_images_from_data_batch.py>
"""
import os
import runpy
import sys
import types

import numpy as np

# imgaug 0.4 still uses np.sctypes, which NumPy 2 removed -> add it back
if not hasattr(np, 'sctypes'):
    np.sctypes = {'int': [np.int8, np.int16, np.int32, np.int64],
                  'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
                  'float': [np.float16, np.float32, np.float64],
                  'complex': [np.complex64, np.complex128],
                  'others': [bool, object, bytes, str, np.void]}

# OpenCV 5 rejects NumPy scalars (e.g. np.float32) in cv2.subtract,
# which the wrinkles code uses -> convert them to Python floats
import cv2
_cv2_subtract = cv2.subtract
def _subtract(a, b, *args, **kwargs):
    a = float(a) if isinstance(a, np.generic) else a
    b = float(b) if isinstance(b, np.generic) else b
    return _cv2_subtract(a, b, *args, **kwargs)
cv2.subtract = _subtract

# Handwritten-text distortion needs TensorFlow; we don't use it -> fake module
stub = types.ModuleType('HandwrittenText.generate')
def get_handwritten(*args, **kwargs):
    raise RuntimeError('handwritten text is disabled in this setup')
stub.get_handwritten = get_handwritten
sys.modules['HandwrittenText.generate'] = stub

gen_dir = os.path.abspath(sys.argv[1])
os.chdir(gen_dir)
sys.path.insert(0, gen_dir)
sys.argv = ['gen_ecg_images_from_data_batch.py'] + sys.argv[2:]
runpy.run_path('gen_ecg_images_from_data_batch.py', run_name='__main__')