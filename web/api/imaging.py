"""Image handling: the transforms of the report, and small PNG/JPEG encoders.

Two preprocessing paths exist:

``tensor_from_pil``   the RAF-DB path of the report: the image is already an
                      aligned square face, so it is only resized to 224.
``tensor_for_upload`` the ImageNet path used by the demo: the shorter side is
                      resized to 256 and a 224 centre crop is taken, which
                      handles photos of any aspect ratio.

Both normalise with the ImageNet statistics.
"""

import base64
import io
import random

from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms as T

from .config import IMAGE_SIZE, MEAN, STD

PAD = 8
RESIZE = 256

_test_tf = T.Compose([T.Resize(IMAGE_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])
_resize = T.Resize(RESIZE)
_centre = T.CenterCrop(IMAGE_SIZE)
_upload_tf = T.Compose([_resize, _centre, T.ToTensor(),
                        T.Normalize(MEAN, STD)])


def to_pil(raw: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)          # phone photos carry a rotation
    return img.convert("RGB")


def tensor_from_bytes(raw: bytes):
    return _test_tf(to_pil(raw))


def tensor_from_pil(img: Image.Image):
    return _test_tf(img)


def upload_crop(img: Image.Image) -> Image.Image:
    """The 224 square the network sees for an arbitrary upload."""
    return _centre(_resize(img))


def tensor_for_upload(img: Image.Image):
    return _upload_tf(img)


def data_url(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def padded(img: Image.Image) -> Image.Image:
    base = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return ImageOps.expand(base, border=PAD, fill=(0, 0, 0))


def crop_window(canvas: Image.Image, i: int, j: int) -> Image.Image:
    return canvas.crop((i, j, i + IMAGE_SIZE, j + IMAGE_SIZE))


def weak_view(img: Image.Image, rng: random.Random):
    """One weak view: pad, crop, maybe flip. Returns the view and its window."""
    canvas = padded(img)
    i = rng.randint(0, 2 * PAD)
    j = rng.randint(0, 2 * PAD)
    view = crop_window(canvas, i, j)
    flip = rng.random() < 0.5
    if flip:
        view = view.transpose(Image.FLIP_LEFT_RIGHT)
    return view, {"crop": [i, j], "size": IMAGE_SIZE, "padding": PAD, "flip": flip}


def strong_view(img: Image.Image, rng: random.Random, blur_sigma: float = 0.0):
    """RandAugment on the raw image, then the weak pipeline.

    ``blur_sigma`` > 0 inserts the Gaussian blur of the blur arm after the
    resize, with probability 0.5 and sigma drawn uniformly from [0.1, sigma].
    """
    import PIPELINE.utils as U

    class Traced(U.ReferenceRandAugment):
        """The released RandAugment, recording which operations it drew."""

        def __call__(self, image):
            self.names = []
            for op, lo, hi in random.choices(self.OPS, k=self.n):
                self.names.append(op.__name__.lstrip("_"))
                image = op(image, lo + (hi - lo) * random.random())
            self.names.append("cutout")
            return U._cutout(image, random.random() * 0.5)

    saved = random.getstate()
    random.seed(rng.randrange(1 << 30))
    try:
        aug = Traced(3, 5)
        out = aug(img)
        names = list(aug.names)
    finally:
        random.setstate(saved)

    out = out.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    if blur_sigma > 0 and rng.random() < 0.5:
        sigma = rng.uniform(0.1, blur_sigma)
        out = out.filter(ImageFilter.GaussianBlur(radius=sigma))
        names.append(f"blur sigma={sigma:.2f}")

    view, win = weak_view(out, rng)
    win["ops"] = names
    return view, win


def probs_bar(probs, classes):
    return [{"label": c, "p": round(float(p), 4)}
            for c, p in zip(classes, probs)]
