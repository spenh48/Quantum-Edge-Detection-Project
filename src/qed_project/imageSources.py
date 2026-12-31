"""
Pluggable image source interfaces for 2D, 3D, and live CV inputs.

All sources yield standardized ImageFrame objects so downstream quantum
pipelines never depend on how or where frames are acquired.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from itertools import islice
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np
import requests
from PIL import Image

from pathlib import Path

FrameLayout = Literal["HW", "HWC", "DHW", "DHWC"]


@dataclass(frozen=True)
class ImageFrame:
    """Standardized frame container shared across static, 3D, and live sources.

    Attributes:
        data:      NumPy array matching `layout` (e.g., uint8 RGB in HWC).
        layout:    Explicit axis order so (H, W, 3) color and (D, H, W) 3D
                   volumes are never ambiguous.
        source_id: Identifier such as dataset row, URL, filename, or timestamp.
        metadata:  Arbitrary labels, original resolution, or sensor metadata.
    """

    data: np.ndarray
    layout: FrameLayout
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_3d(self) -> bool:
        return self.layout in ("DHW", "DHWC")

    @property
    def is_color(self) -> bool:
        return self.layout in ("HWC", "DHWC")


class ImageSource(ABC):
    """Abstract base class for any swappable image or sensor stream."""

    @abstractmethod
    def frames(self) -> Iterator[ImageFrame]:
        """Yield ImageFrame objects sequentially."""

    def __iter__(self) -> Iterator[ImageFrame]:
        return self.frames()

    def take(self, count: int) -> list[ImageFrame]:
        """Fetch up to `count` frames from this source."""
        return list(islice(self.frames(), count))

    def first(self) -> ImageFrame:
        """Fetch the first available frame from this source."""
        items = self.take(1)
        if not items:
            raise StopIteration("ImageSource yielded no frames.")
        return items[0]

    def close(self) -> None:
        """Release underlyiSelfs or hardware handles (override if needed)."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class HuggingFaceImageSource(ImageSource):
    """Stream 2D color images from any public Hugging Face image dataset.

    Uses the public Dataset Viewer /rows endpoint (requests + Pillow only).
    """

    API_URL = "https://datasets-server.huggingface.co/rows"
    MAX_PAGE_SIZE = 100

    def __init__(
        self,
        dataset: str = "uoft-cs/cifar100",
        config: str = "cifar100",
        split: str = "train",
        offset: int = 0,
        limit: int = 5,
        image_column: str | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.split = split
        self.offset = offset
        self.limit = limit
        self.image_column = image_column
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "qed-project/0.1"})

    def _detect_image_column(self, features: list[dict[str, Any]]) -> str:
        if self.image_column is not None:
            return self.image_column
        for feat in features:
            ftype = feat.get("type")
            if isinstance(ftype, dict) and ftype.get("_type") == "Image":
                return str(feat["name"])
        raise ValueError(
            f"No Image column found in {self.dataset}; specify image_column explicitly."
        )

    def frames(self) -> Iterator[ImageFrame]:
        remaining = self.limit
        current_offset = self.offset

        while remaining > 0:
            batch_size = min(remaining, self.MAX_PAGE_SIZE)
            resp = self._session.get(
                self.API_URL,
                params={
                    "dataset": self.dataset,
                    "config": self.config,
                    "split": self.split,
                    "offset": current_offset,
                    "length": batch_size,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()

            rows = payload.get("rows", [])
            if not rows:
                break

            img_col = self._detect_image_column(payload.get("features", []))

            for item in rows:
                row_idx = item["row_idx"]
                row = item["row"]
                img_meta = row[img_col]
                img_resp = self._session.get(img_meta["src"], timeout=self.timeout)
                img_resp.raise_for_status()

                pil_img = Image.open(BytesIO(img_resp.content)).convert("RGB")
                arr = np.asarray(pil_img, dtype=np.uint8)
                extra_meta = {k: v for k, v in row.items() if k != img_col}
                extra_meta["original_shape"] = arr.shape

                yield ImageFrame(
                    data=arr,
                    layout="HWC",
                    source_id=f"{self.dataset}[{self.split}:{row_idx}]",
                    metadata=extra_meta,
                )

            fetched = len(rows)
            remaining -= fetched
            current_offset += fetched
            if fetched < batch_size:
                break

    def close(self) -> None:
        self._session.close()


class URLImageSource(ImageSource):
    """Fetch 2D color images from a list of direct HTTP/HTTPS URLs."""

    def __init__(self, urls: Sequence[str], timeout: float = 20.0) -> None:
        self.urls = list(urls)
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "qed-project/0.1"})

    def frames(self) -> Iterator[ImageFrame]:
        for url in self.urls:
            resp = self._session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            pil_img = Image.open(BytesIO(resp.content)).convert("RGB")
            arr = np.asarray(pil_img, dtype=np.uint8)
            yield ImageFrame(
                data=arr,
                layout="HWC",
                source_id=url,
                metadata={"original_shape": arr.shape},
            )

    def close(self) -> None:
        self._session.close()


class ArrayImageSource(ImageSource):
    """Wrap in-memory NumPy arrays (2D, RGB, or 3D) behind the ImageSource API."""

    def __init__(
        self,
        arrays: Sequence[np.ndarray],
        layout: FrameLayout = "HWC",
        prefix: str = "array",
    ) -> None:
        self.arrays = [np.asarray(a) for a in arrays]
        self.layout = layout
        self.prefix = prefix

    def frames(self) -> Iterator[ImageFrame]:
        for idx, arr in enumerate(self.arrays):
            yield ImageFrame(
                data=arr,
                layout=self.layout,
                source_id=f"{self.prefix}:{idx}",
                metadata={"original_shape": arr.shape},
            )

class MedMNIST3DSource(ImageSource):
    """Stream real 8-bit 3D biomedical volumes from MedMNIST3D on Zenodo.

    Supported datasets:
        'organmnist3d'    (Abdominal CT organs)
        'vesselmnist3d'   (3D intracranial blood vessel MRA)
        'nodulemnist3d'   (Chest CT lung nodules)
        'fracturemnist3d' (3D rib fracture CT)
        'adrenalmnist3d'  (3D adrenal gland CT)
        'synapsemnist3d'  (3D electron microscopy synapses)
    """

    ZENODO_BASE = "https://zenodo.org/records/10519652/files"
    SUPPORTED_DATASETS = (
        "organmnist3d",
        "vesselmnist3d",
        "nodulemnist3d",
        "fracturemnist3d",
        "adrenalmnist3d",
        "synapsemnist3d",
    )

    def __init__(
        self,
        dataset: str = "vesselmnist3d",
        split: Literal["train", "val", "test"] = "test",
        size: Literal[28, 64] = 28,
        offset: int = 0,
        limit: int = 5,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        if dataset not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset {dataset!r}; choose from {self.SUPPORTED_DATASETS}."
            )
        if size not in (28, 64):
            raise ValueError(f"size must be 28 or 64, got {size}.")
        self.dataset = dataset
        self.split = split
        self.size = size
        self.offset = offset
        self.limit = limit
        self.timeout = timeout
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path.home() / ".cache" / "qed_project" / "medmnist3d"
        )

    def _ensure_downloaded(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{self.dataset}.npz" if self.size == 28 else f"{self.dataset}_64.npz"
        local_path = self.cache_dir / filename
        if local_path.exists():
            return local_path

        url = f"{self.ZENODO_BASE}/{filename}?download=1"
        print(f"Downloading {filename} from Zenodo to {local_path} ...")
        resp = requests.get(url, stream=True, timeout=self.timeout)
        resp.raise_for_status()
        tmp_path = local_path.with_suffix(".tmp")
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
        tmp_path.replace(local_path)
        return local_path

    def frames(self) -> Iterator[ImageFrame]:
        npz_path = self._ensure_downloaded()
        with np.load(npz_path) as data:
            volumes = data[f"{self.split}_images"]
            labels = data[f"{self.split}_labels"]

            end = min(len(volumes), self.offset + self.limit)
            for idx in range(self.offset, end):
                vol = np.asarray(volumes[idx], dtype=np.uint8)
                label_val = int(np.asarray(labels[idx]).squeeze())
                yield ImageFrame(
                    data=vol,
                    layout="DHW",
                    source_id=f"{self.dataset}_{self.size}[{self.split}:{idx}]",
                    metadata={
                        "label": label_val,
                        "original_shape": vol.shape,
                        "bit_depth": 8,
                    },
                )

class NASAImageSource(ImageSource):
    """Stream astronomy/space images from the public NASA Image Library API."""

    API_URL = "https://images-api.nasa.gov/search"

    def __init__(
        self,
        query: str = "James Webb nebula",
        limit: int = 3,
        page: int = 1,
        timeout: float = 25.0,
    ) -> None:
        self.query = query
        self.limit = limit
        self.page = page
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "qed-project/0.1"})

    def _pick_image_url(self, item: dict[str, Any]) -> str | None:
        preview_url: str | None = None
        for link in item.get("links", []):
            if link.get("render") == "image" and link.get("href"):
                preview_url = str(link["href"])
                break

        manifest_url = item.get("href")
        if manifest_url:
            try:
                manifest = self._session.get(manifest_url, timeout=self.timeout).json()
                for suffix in ("~medium.jpg", "~small.jpg", "~large.jpg"):
                    for url in manifest:
                        if isinstance(url, str) and url.lower().endswith(suffix):
                            return url.replace("http://", "https://", 1)
            except Exception:
                pass

        return preview_url.replace("http://", "https://", 1) if preview_url else None

    def frames(self) -> Iterator[ImageFrame]:
        resp = self._session.get(
            self.API_URL,
            params={
                "q": self.query,
                "media_type": "image",
                "page": self.page,
                "page_size": max(self.limit * 2, 10),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        items = resp.json().get("collection", {}).get("items", [])

        yielded = 0
        for item in items:
            if yielded >= self.limit:
                break
            img_url = self._pick_image_url(item)
            if img_url is None:
                continue

            img_resp = self._session.get(img_url, timeout=self.timeout)
            img_resp.raise_for_status()
            pil_img = Image.open(BytesIO(img_resp.content)).convert("RGB")
            arr = np.asarray(pil_img, dtype=np.uint8)

            meta = item.get("data", [{}])[0]
            nasa_id = meta.get("nasa_id", f"nasa:{yielded}")
            yield ImageFrame(
                data=arr,
                layout="HWC",
                source_id=f"nasa:{nasa_id}",
                metadata={
                    "title": meta.get("title", ""),
                    "date_created": meta.get("date_created", ""),
                    "original_shape": arr.shape,
                    "url": img_url,
                },
            )
            yielded += 1

    def close(self) -> None:
        self._session.close()

class OpenCVCameraSource(ImageSource):
    """Stream live RGB frames from a local webcam or USB camera via OpenCV."""

    def __init__(
        self,
        device_index: int = 0,
        flip_horizontal: bool = True,
        width: int | None = 640,
        height: int | None = 480,
        use_dshow: bool = False,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.device_index = device_index
        self.flip_horizontal = flip_horizontal

        backend = cv2.CAP_DSHOW if use_dshow else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(device_index, backend)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera at device_index={device_index} "
                f"(use_dshow={use_dshow})."
            )
        # Keep capture buffer minimal so frames stay fresh during Aer simulation
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def frames(self) -> Iterator[ImageFrame]:
        idx = 0
        while self._cap.isOpened():
            ok, bgr = self._cap.read()
            if not ok:
                break
            if self.flip_horizontal:
                bgr = self._cv2.flip(bgr, 1)
            rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
            yield ImageFrame(
                data=rgb,
                layout="HWC",
                source_id=f"cam{self.device_index}:{idx}",
                metadata={"original_shape": rgb.shape, "frame_index": idx},
            )
            idx += 1

    def close(self) -> None:
        if self._cap.isOpened():
            self._cap.release()