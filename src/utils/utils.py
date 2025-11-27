# MIT License
#
# Copyright (c) 2018 Tom Runia
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to conditions.
#
# Author: Tom Runia
# Date Created: 2018-12-10

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import numpy as np
import skimage
import matplotlib.pyplot as plt

import torch
import torchvision

################################################################################

ToPIL = torchvision.transforms.ToPILImage()
Grayscale = torchvision.transforms.Grayscale()
RandomCrop = torchvision.transforms.RandomCrop

def get_device(device='cuda:0'):
    assert isinstance(device, str)
    num_cuda = torch.cuda.device_count()

    if 'cuda' in device:
        if num_cuda > 0:
            # Found CUDA device, use the GPU
            return torch.device(device)
        # Fallback to CPU
        print('No CUDA devices found, falling back to CPU')
        device = 'cpu'

    if not torch.backends.mkl.is_available():
        raise NotImplementedError(
            'torch.fft on the CPU requires MKL back-end. ' +
            'Please recompile your PyTorch distribution.')
    return torch.device('cpu')

def load_image_batch(image_file, batch_size, image_size=200):
    if not os.path.isfile(image_file):
        raise FileNotFoundError('Image file not found on disk: {}'.format(image_file))
    im = ToPIL(skimage.io.imread(image_file))
    im = Grayscale(im)
    im_batch = np.zeros((batch_size, image_size, image_size), np.float32)
    for i in range(batch_size):
        im_batch[i] = RandomCrop(image_size)(im)
    # insert channels dim and rescale
    return im_batch[:,None,:,:]/255.

def extract_single_example(coeff_batch, example_idx=0):
    """
    Extract a single example from a batch of pyramid coefficients.

    This function processes a batch of steerable pyramid coefficients and extracts
    the coefficients corresponding to a single example (specified by index). The
    coefficients are converted from PyTorch tensors to NumPy arrays and moved to CPU.

    Args:
        coeff_batch (list): A list representing pyramid coefficients where each element
                           can be either:
                           - A torch.Tensor (e.g., for lowpass/highpass residuals)
                           - A list of torch.Tensors (e.g., for oriented bandpass filters)
        example_idx (int, optional): The index of the example to extract from the batch.
                                    Defaults to 0.

    Returns:
        list: A list with the same structure as coeff_batch, but containing only the
              coefficients for the specified example as NumPy arrays. Each tensor is
              detached, moved to CPU, and converted to NumPy format.

    Raises:
        ValueError: If coeff_batch is not a list.
        ValueError: If a level in coeff_batch has an unsupported type (not a tensor
                    or list of tensors).

    Example:
        >>> batch_coeffs = [highpass_batch, [orient0_batch, orient1_batch], lowpass_batch]
        >>> single_example = extract_single_example(batch_coeffs, example_idx=2)
        >>> # Returns coefficients for the 3rd example in the batch as NumPy arrays
    """
    if not isinstance(coeff_batch, list):
        raise ValueError("Coefficient batch must be a list")
    extracted = []
    for level in coeff_batch:
        if torch.is_tensor(level):
            extracted.append(level[example_idx].detach().cpu().numpy())
        elif isinstance(level, list):
            extracted.append([
                orient[example_idx].detach().cpu().numpy()
                for orient in level
            ])
        else:
            raise ValueError("Unsupported coefficient level type: {}".format(type(level)))
    return extracted

################################################################################

def make_grid_coeff(coeff, normalize=True):
    '''
    Visualization function for building a large image that contains the
    low-pass, high-pass and all intermediate levels in the steerable pyramid. 
    For the complex intermediate bands, the real part is visualized.
    
    Args:
        coeff (list): complex pyramid stored as list containing all levels
        normalize (bool, optional): Defaults to True. Whether to normalize each band
    
    Returns:
        np.ndarray: large image that contains grid of all bands and orientations
    '''
    print("N levels:", len(coeff))
    print("N orientations:", len(coeff[1]))

    def print_types(obj, prefix="coeff"):
        if isinstance(obj, list):
            for i, item in enumerate(obj):
                print_types(item, prefix=f"{prefix}[{i}]")
        else:
            print(f"{prefix}: type={type(obj)}, shape={getattr(obj, 'shape', None)}")

    # Utilisation :
    print_types(coeff)
    band = coeff[1][0]
    dims = band.shape
    print("Band dimensions:", dims)
    M, N = dims[0], dims[1]
    if len(dims) == 3:
        C = dims[2]
    Norients = len(coeff[1])
    out = np.zeros((M * 2 - coeff[-1].shape[0], Norients * N))
    currentx, currenty = 0, 0

    for i in range(1, len(coeff[:-1])):
        for j in range(len(coeff[1])):
            tmp = coeff[i][j].real
            print(tmp.shape)
            m, n = tmp.shape
            if normalize:
                tmp = 255 * tmp/tmp.max()
            tmp[m-1,:] = 255
            tmp[:,n-1] = 255
            out[currentx:currentx+m,currenty:currenty+n] = tmp
            currenty += n
        currentx += coeff[i][0].shape[0]
        currenty = 0

    m, n = coeff[-1].shape
    out[currentx: currentx+m, currenty: currenty+n] = 255 * coeff[-1]/coeff[-1].max()
    out[0,:] = 255
    out[:,0] = 255
    return out.astype(np.uint8)
