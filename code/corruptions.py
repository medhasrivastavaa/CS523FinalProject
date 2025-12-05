import numpy as np
from PIL import Image
from skimage import color

IMAGENET_C_PARAMS = {
    "gaussian_noise": [0.08, 0.12, 0.18, 0.26, 0.38],
    "gaussian_blur": [1, 2, 3, 4, 6],
    "brightness": [0.1, 0.2, 0.3, 0.4, 0.5],
    "contrast": [0.4, 0.3, 0.2, 0.1, 0.05],
    "saturate": [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)],
}


# to map imagenet-C's 5 param's to a continuous [0.0 - 1.0] scale by interpolating intermediary values -  basically converting
# severity (float): Continuous severity from 0.0 (no corruption) to 1.0 (max corruption)
def continuous_to_imagenet_c_param(
    severity,  # from 0.0 (no corruption) to 1.0 (max corruption)
    param_list,  # list, ImageNet-C parameter values for 5 levels
    # returns the interpolated/translated parameter value - e.g. if severity level 0.5, interpolating from list of [2,4] would return 3
):
    if severity == 0.0:
        return 0.0

    # map [0, 1] to ImageNet-C levels [1, 5]
    level = severity * 5.0

    if level <= 0:
        return 0.0
    elif level >= 5:
        return param_list[-1]
    else:
        # Linear interpolation between adjacent ImageNet-C levels
        idx = int(level) - 1  # 0-indexed
        if idx < 0:
            idx = 0
        if idx >= len(param_list) - 1:
            return param_list[-1]

        # Interpolate: value = start + fraction * (end - start)
        frac = level - (idx + 1)
        return param_list[idx] + frac * (param_list[idx + 1] - param_list[idx])


def apply_gaussian_noise(image, severity):
    if severity == 0.0:
        return image

    c = continuous_to_imagenet_c_param(severity, IMAGENET_C_PARAMS["gaussian_noise"])

    # Convert PIL to numpy array
    x = np.array(image, dtype=np.uint8)

    # Use official imagecorruptions implementation
    # manually apply the corruption with interpolated parameter
    # instead of calling ic.gaussian_noise(x, severity) which only accepts discrete levels
    x_normalized = x / 255.0
    corrupted = np.clip(x_normalized + np.random.normal(size=x.shape, scale=c), 0, 1)
    corrupted_uint8 = (corrupted * 255).astype(np.uint8)

    return Image.fromarray(corrupted_uint8)


def apply_gaussian_blur(image, severity):
    if severity == 0.0:
        return image

    sigma = continuous_to_imagenet_c_param(severity, IMAGENET_C_PARAMS["gaussian_blur"])

    x = np.array(image, dtype=np.uint8)

    # Use scikit-image gaussian (same as imagecorruptions uses)
    from skimage.filters import gaussian

    x_normalized = x / 255.0
    corrupted = gaussian(
        x_normalized, sigma=sigma, channel_axis=-1, preserve_range=False
    )
    corrupted_uint8 = np.clip(corrupted * 255, 0, 255).astype(np.uint8)

    return Image.fromarray(corrupted_uint8)


def apply_brightness(image, severity):
    if severity == 0.0:
        return image

    c = continuous_to_imagenet_c_param(severity, IMAGENET_C_PARAMS["brightness"])
    x = np.array(image, dtype=np.uint8)

    # Use official imagecorruptions approach (via skimage)
    x_normalized = x / 255.0
    hsv = color.rgb2hsv(x_normalized)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + c, 0, 1)
    rgb = color.hsv2rgb(hsv)
    corrupted_uint8 = (rgb * 255).astype(np.uint8)

    return Image.fromarray(corrupted_uint8)


def apply_contrast(image, severity):
    if severity == 0.0:
        return image

    c = continuous_to_imagenet_c_param(severity, IMAGENET_C_PARAMS["contrast"])
    x = np.array(image, dtype=np.float32) / 255.0

    # Use official imagecorruptions approach
    means = np.mean(x, axis=(0, 1), keepdims=True)
    corrupted = np.clip((x - means) * c + means, 0, 1)
    corrupted_uint8 = (corrupted * 255).astype(np.uint8)

    return Image.fromarray(corrupted_uint8)


def continuous_to_imagenet_c_param_tuple(severity, param_list):
    """
    Map continuous severity to ImageNet-C parameter (for tuple parameters like saturation).

    For saturation, parameters are (multiply, add) tuples. We interpolate both components.

    Args:
        severity (float): Continuous severity [0.0, 1.0]
        param_list (list of tuples): ImageNet-C parameter tuples

    Returns:
        tuple: Interpolated (multiply, add) values
    """
    if severity == 0.0:
        return (1.0, 0.0)  # No change: multiply by 1, add 0

    level = severity * 5.0

    if level <= 0:
        return (1.0, 0.0)
    elif level >= 5:
        return param_list[-1]
    else:
        idx = int(level) - 1
        if idx < 0:
            idx = 0
        if idx >= len(param_list) - 1:
            return param_list[-1]

        # Interpolate both components of the tuple
        frac = level - (idx + 1)
        mult1, add1 = param_list[idx]
        mult2, add2 = param_list[idx + 1]

        mult_interp = mult1 + frac * (mult2 - mult1)
        add_interp = add1 + frac * (add2 - add1)

        return (mult_interp, add_interp)


def apply_saturation(image, severity):
    if severity == 0.0:
        return image

    # Get interpolated parameters (multiply, add)
    mult, add = continuous_to_imagenet_c_param_tuple(
        severity, IMAGENET_C_PARAMS["saturate"]
    )

    # Convert PIL to numpy array
    x = np.array(image, dtype=np.uint8)

    # Use official imagecorruptions approach (via skimage)
    from skimage import color

    x_normalized = x / 255.0
    hsv = color.rgb2hsv(x_normalized)

    # Apply saturation transformation: S_new = S * mult + add
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * mult + add, 0, 1)

    # Convert back to RGB
    rgb = color.hsv2rgb(hsv)
    corrupted_uint8 = (rgb * 255).astype(np.uint8)

    return Image.fromarray(corrupted_uint8)


def apply_composed_corruption(image, corruption1, severity1, corruption2, severity2):
    """
    Apply two corruptions in sequence with continuous severity levels.

    Args:
        image (PIL.Image): Input image
        corruption1 (str): First corruption name
        severity1 (float): First corruption severity [0.0, 1.0]
        corruption2 (str): Second corruption name
        severity2 (float): Second corruption severity [0.0, 1.0]

    Returns:
        PIL.Image: Image with both corruptions applied
    """
    # Corruption function mapping
    corruption_functions = {
        "blur": apply_gaussian_blur,
        "noise": apply_gaussian_noise,
        "brightness": apply_brightness,
        "contrast": apply_contrast,
        "saturation": apply_saturation,
    }

    # Apply first corruption
    if corruption1 in corruption_functions:
        image = corruption_functions[corruption1](image, severity1)
    else:
        raise ValueError(f"Unknown corruption: {corruption1}")

    # Apply second corruption
    if corruption2 in corruption_functions:
        image = corruption_functions[corruption2](image, severity2)
    else:
        raise ValueError(f"Unknown corruption: {corruption2}")

    return image
