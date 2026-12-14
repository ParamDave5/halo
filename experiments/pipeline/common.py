"""Helpers shared by all converters (plan 4.2, 4.3): per-row seeds, option shuffling, image conversion."""
import hashlib
import io
import random
import string

from PIL import Image, ImageOps

GLOBAL_SEED = "inkling3d-v1"   # changing this reshuffles every row's options
MAX_SIDE = 1024                # plan 4.2: JPEG, RGB, at most 1024 px on the long side
JPEG_QUALITY = 90


def row_seed(row_id):
    """A fixed seed per row, so reruns shuffle identically regardless of processing order."""
    return int(hashlib.sha256(f"{GLOBAL_SEED}:{row_id}".encode()).hexdigest()[:16], 16)


def shuffle_options(options, correct_index, seed):
    """Shuffle options with the row's seed. Returns (shuffled options, letter of the correct one)."""
    if len(set(options)) != len(options):
        raise ValueError(f"duplicate options: {options}")
    if not 0 <= correct_index < len(options) or len(options) > 26:
        raise ValueError(f"bad options or index: {options}, {correct_index}")
    order = list(range(len(options)))
    random.Random(seed).shuffle(order)
    return [options[i] for i in order], string.ascii_uppercase[order.index(correct_index)]


def format_options(question, options):
    """Append lettered options in the layout used by every row."""
    lines = [f"{string.ascii_uppercase[i]}. {opt}" for i, opt in enumerate(options)]
    return question.rstrip() + "\nOptions:\n" + "\n".join(lines)


def to_jpeg(image_bytes):
    """Decode any image, flatten transparency onto white, cap the long side, re-encode as JPEG."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.getchannel("A"))
    else:
        img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def content_hash(data):
    """Short hash of raw bytes, used for group IDs (all questions on one image share a split)."""
    return hashlib.sha1(data).hexdigest()[:16]
