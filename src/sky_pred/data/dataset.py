import os
import re
from glob import glob
from datetime import datetime, timedelta

import numpy as np
import tensorflow as tf
from PIL import Image


TIMESTAMP_RE = re.compile(r"(\d{14})")


def parse_timestamp(filename: str) -> datetime | None:
    """
    Extract a timestamp from a filename in YYYYMMDDHHMMSS format.

    Parameters
    ----------
    filename : str
        File path or filename containing a 14-digit timestamp.

    Returns
    -------
    datetime | None
        Parsed timestamp if found, otherwise None.
    """
    base = os.path.basename(filename)
    match = TIMESTAMP_RE.search(base)
    if not match:
        return None

    ts_str = match.group(1)
    return datetime.strptime(ts_str, "%Y%m%d%H%M%S")


def index_images_by_timestamp(directory: str) -> dict:
    """
    Index image file paths by timestamp.

    Parameters
    ----------
    directory : str
        Directory containing image files.

    Returns
    -------
    dict
        Dictionary mapping datetime timestamps to file paths.
    """
    index = {}
    files = sorted(glob(os.path.join(directory, "*")))

    for path in files:
        ts = parse_timestamp(path)
        if ts is None:
            continue
        index[ts] = path

    return index


def build_sequences(
    index: dict,
    input_length: int,
    prediction_length: int,
    step_seconds: int,
) -> list[tuple[list[str], list[str]]]:
    """
    Build contiguous input/target image sequences from a timestamp index.

    Parameters
    ----------
    index : dict
        Dictionary mapping timestamps to image paths.
    input_length : int
        Number of historical input frames.
    prediction_length : int
        Number of future target frames.
    step_seconds : int
        Time step between consecutive frames in seconds.

    Returns
    -------
    list[tuple[list[str], list[str]]]
        List of (input_paths, target_paths) tuples.
    """
    sequences = []
    timestamps = sorted(index.keys())
    timestamp_set = set(timestamps)
    step = timedelta(seconds=step_seconds)

    total_length = input_length + prediction_length

    for start_time in timestamps:
        full_ts = [start_time + i * step for i in range(total_length)]

        if full_ts[0].date() != full_ts[-1].date():
            continue

        if not all(ts in timestamp_set for ts in full_ts):
            continue

        if not all((b - a) == step for a, b in zip(full_ts[:-1], full_ts[1:])):
            continue

        input_ts = full_ts[:input_length]
        target_ts = full_ts[input_length:]

        input_paths = [index[ts] for ts in input_ts]
        target_paths = [index[ts] for ts in target_ts]

        sequences.append((input_paths, target_paths))

    return sequences


def create_circular_mask(
    height: int,
    width: int,
    center: tuple[int, int] | None = None,
    radius: int | None = None,
) -> np.ndarray:
    """
    Create a circular mask for sky-image cropping.

    Parameters
    ----------
    height : int
        Image height.
    width : int
        Image width.
    center : tuple[int, int] | None
        Circle center as (x, y). Defaults to image center.
    radius : int | None
        Circle radius. Defaults to the largest circle fitting in the frame.

    Returns
    -------
    np.ndarray
        Float32 mask with shape (height, width).
    """
    if center is None:
        center = (width // 2, height // 2)

    if radius is None:
        radius = min(center[0], center[1], width - center[0], height - center[1])

    y_grid, x_grid = np.ogrid[:height, :width]
    dist_sq = (x_grid - center[0]) ** 2 + (y_grid - center[1]) ** 2
    mask = dist_sq <= radius**2

    return mask.astype(np.float32)


def verify_sequence(paths_list: list[str]) -> bool:
    """
    Check whether all images in a sequence can be opened successfully.

    Parameters
    ----------
    paths_list : list[str]
        List of image file paths.

    Returns
    -------
    bool
        True if all files are valid, False otherwise.
    """
    for path in paths_list:
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                img.load()
        except Exception:
            print(f"Removing sequence because of bad file: {path}")
            return False

    return True


def load_sequence(
    input_paths: list[str],
    target_paths: list[str],
) -> tuple[list[str], list[str]] | None:
    """
    Return a sequence if all files exist.

    Parameters
    ----------
    input_paths : list[str]
        Input image paths.
    target_paths : list[str]
        Target image paths.

    Returns
    -------
    tuple[list[str], list[str]] | None
        Valid sequence or None if any file is missing.
    """
    if all(os.path.exists(path) for path in input_paths + target_paths):
        return input_paths, target_paths
    return None


def load_all_sequences(
    sequences: list[tuple[list[str], list[str]]],
) -> list[tuple[list[str], list[str]]]:
    """
    Filter sequences to those whose files all exist.

    Parameters
    ----------
    sequences : list[tuple[list[str], list[str]]]
        Candidate sequences.

    Returns
    -------
    list[tuple[list[str], list[str]]]
        Valid sequences only.
    """
    valid_sequences = []

    for input_paths, target_paths in sequences:
        result = load_sequence(input_paths, target_paths)
        if result is not None:
            valid_sequences.append(result)

    return valid_sequences


def filter_corrupt_sequences(
    sequences: list[tuple[list[str], list[str]]],
) -> list[tuple[list[str], list[str]]]:
    """
    Remove sequences containing unreadable image files.

    Parameters
    ----------
    sequences : list[tuple[list[str], list[str]]]
        Candidate sequences.

    Returns
    -------
    list[tuple[list[str], list[str]]]
        Sequences whose images pass verification.
    """
    cleaned_sequences = []

    for input_paths, target_paths in sequences:
        if verify_sequence(input_paths + target_paths):
            cleaned_sequences.append((input_paths, target_paths))

    return cleaned_sequences


def sequence_generator(
    sequences: list[tuple[list[str], list[str]]],
):
    """
    Yield input and target path lists for tf.data.

    Parameters
    ----------
    sequences : list[tuple[list[str], list[str]]]
        Sequence path pairs.

    Yields
    ------
    tuple[list[str], list[str]]
        Input paths and target paths.
    """
    for input_paths, target_paths in sequences:
        yield input_paths, target_paths


def load_and_preprocess_tf(
    input_paths,
    target_paths,
    mask,
    size: tuple[int, int] = (128, 128),
):
    """
    Load, resize, normalize, and mask image sequences.

    Parameters
    ----------
    input_paths : tf.Tensor
        Tensor of input image paths.
    target_paths : tf.Tensor
        Tensor of target image paths.
    mask : np.ndarray
        Circular mask.
    size : tuple[int, int]
        Output image size.

    Returns
    -------
    tuple[tf.Tensor, tf.Tensor]
        Preprocessed input and target tensors.
    """
    mask_tensor = tf.convert_to_tensor(mask, dtype=tf.float32)

    def _load_image(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, size)
        img = img * mask_tensor[..., None]
        return img

    x = tf.map_fn(_load_image, input_paths, fn_output_signature=tf.float32)
    y = tf.map_fn(_load_image, target_paths, fn_output_signature=tf.float32)

    return x, y


def build_tf_dataset(
    sequences: list[tuple[list[str], list[str]]],
    mask,
    size: tuple[int, int] = (128, 128),
    batch_size: int = 8,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """
    Build a TensorFlow dataset from image path sequences.

    Parameters
    ----------
    sequences : list[tuple[list[str], list[str]]]
        Valid input/target path pairs.
    mask : np.ndarray
        Circular mask.
    size : tuple[int, int]
        Output image size.
    batch_size : int
        Batch size.
    shuffle : bool
        Whether to shuffle sequences.

    Returns
    -------
    tf.data.Dataset
        Batched and prefetched TensorFlow dataset.
    """
    ds = tf.data.Dataset.from_generator(
        lambda: sequence_generator(sequences),
        output_signature=(
            tf.TensorSpec(shape=(None,), dtype=tf.string),
            tf.TensorSpec(shape=(None,), dtype=tf.string),
        ),
    )

    if shuffle:
        ds = ds.shuffle(buffer_size=len(sequences))

    ds = ds.map(
        lambda x, y: load_and_preprocess_tf(x, y, mask, size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds