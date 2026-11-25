"""Fetch native HMI chunks without downloading unused NetCDF channels."""

import io
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import h5netcdf
import h5py

HMI_CHANNELS = ("hmi_m", "hmi_bx", "hmi_by", "hmi_bz")
SYSTEM_ATTRIBUTES = {
    "DIMENSION_LIST",
    "REFERENCE_LIST",
    "CLASS",
    "NAME",
    "_Netcdf4Dimid",
    "_Netcdf4Coordinates",
    "_NCProperties",
}


class RangeReader(io.RawIOBase):
    """Seekable HTTP object with a small metadata cache and strict ranges.

    Parameters
    ----------
    url : str
        Public HTTP object supporting HEAD and single-range GET requests.
    block_size : int, default 262144
        Metadata read-ahead size. Large payload reads bypass this cache.
    """

    def __init__(self, url: str, block_size: int = 256 * 1024) -> None:
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.position = 0
        self.bytes_received = 0
        self.requests = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.counter_lock = threading.Lock()
        with self._request(Request(url, method="HEAD")) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag", "")

    @staticmethod
    def _request(request: Request) -> HTTPResponse:
        for attempt in range(3):
            try:
                return urlopen(request, timeout=120)
            except OSError as error:
                if (
                    isinstance(error, HTTPError)
                    and error.code in (400, 401, 403, 404, 412)
                ) or attempt == 2:
                    raise
                time.sleep(2**attempt)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = offset + (
            self.position if whence == 1 else self.size if whence == 2 else 0
        )
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError("Invalid HTTP file seek.")
        self.position = position
        return position

    def fetch(self, start: int, size: int) -> bytes:
        """Fetch an exact byte range without mutating the seek position."""
        if not size:
            return b""
        end = start + size - 1
        headers = {
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
        }
        if self.etag:
            headers["If-Match"] = self.etag
        for attempt in range(3):
            try:
                with self._request(
                    Request(self.url, headers=headers)
                ) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range") != expected
                    ):
                        raise ValueError(
                            "Server did not honor the requested byte range; refusing a whole-file transfer."
                        )
                    data = response.read(size + 1)
                with self.counter_lock:
                    self.bytes_received += len(data)
                    self.requests += 1
                if len(data) != size:
                    raise OSError("Incomplete HTTP range response.")
                return data
            except (OSError, HTTPException) as error:
                if isinstance(error, HTTPError) and error.code in (
                    400,
                    401,
                    403,
                    404,
                    412,
                ):
                    raise
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Unreachable range retry state.")

    def read(self, size: int = -1) -> bytes:
        size = max(
            0, min(self.size - self.position, self.size if size < 0 else size)
        )
        if not size:
            return b""
        if size > self.block_size:
            data = self.fetch(self.position, size)
            self.position += len(data)
            return data
        pieces = []
        stop = self.position + size
        while self.position < stop:
            block = self.position // self.block_size
            start = block * self.block_size
            if block not in self.cache:
                self.cache[block] = self.fetch(
                    start, min(self.block_size, self.size - start)
                )
            self.cache.move_to_end(block)
            data = self.cache[block]
            count = min(
                stop - self.position, len(data) - (self.position - start)
            )
            pieces.append(
                data[self.position - start : self.position - start + count]
            )
            self.position += count
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
        return b"".join(pieces)

    def readinto(self, buffer: bytearray) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


@dataclass(frozen=True)
class Chunk:
    channel: str
    coordinate: tuple[int, ...]
    offset: int
    size: int
    filter_mask: int


def _attributes(attributes: h5py.AttributeManager) -> dict:
    return {
        key: value
        for key, value in attributes.items()
        if key not in SYSTEM_ATTRIBUTES
    }


def download_hmi(url: str, destination: Path, connections: int = 2) -> dict:
    """Copy native compressed HMI chunks and metadata into a small NetCDF.

    Notes
    -----
    Raw HDF5 chunks preserve exact floating-point bits, compression filters,
    invalid pixels and channel metadata. No pixel resampling is performed.
    The source ETag guards every range against changes during the transfer.
    """
    if connections < 1:
        raise ValueError("connections must be positive.")
    temporary = destination.with_suffix(".part.nc")
    started = time.monotonic()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with RangeReader(url) as remote:
            chunks = []
            with (
                h5py.File(remote, "r") as source,
                h5netcdf.File(temporary, "w") as output,
            ):
                output.attrs.update(_attributes(source.attrs))
                if "hmi_m" not in source:
                    raise ValueError("AWS observation has no hmi_m channel.")
                for name in HMI_CHANNELS:
                    if name not in source:
                        continue
                    plane = source[name]
                    if plane.ndim != 2 or plane.chunks is None:
                        raise ValueError(
                            f"Selective download requires chunked two-dimensional HMI data: {name}"
                        )
                    dimensions = (f"{name}_y", f"{name}_x")
                    for dimension, size in zip(
                        dimensions, plane.shape, strict=True
                    ):
                        output.dimensions[dimension] = size
                    options = dict(
                        chunks=plane.chunks,
                        shuffle=plane.shuffle,
                        fletcher32=plane.fletcher32,
                    )
                    if plane.compression:
                        options.update(
                            compression=plane.compression,
                            compression_opts=plane.compression_opts,
                        )
                    if plane.scaleoffset is not None:
                        options["scaleoffset"] = plane.scaleoffset
                    variable = output.create_variable(
                        name,
                        dimensions,
                        dtype=plane.dtype,
                        fillvalue=plane.fillvalue,
                        **options,
                    )
                    variable.attrs.update(_attributes(plane.attrs))
                    for index in range(plane.id.get_num_chunks()):
                        info = plane.id.get_chunk_info(index)
                        chunks.append(
                            Chunk(
                                name,
                                info.chunk_offset,
                                info.byte_offset,
                                info.size,
                                info.filter_mask,
                            )
                        )
            # Keep network I/O outside HDF5's global lock. At most one result
            # per connection is buffered, even for finely chunked inputs.
            with (
                h5py.File(temporary, "r+") as output,
                ThreadPoolExecutor(max_workers=connections) as pool,
            ):
                remaining = iter(chunks)
                pending = []
                for chunk in remaining:
                    pending.append(
                        (
                            chunk,
                            pool.submit(
                                remote.fetch, chunk.offset, chunk.size
                            ),
                        )
                    )
                    if len(pending) == connections:
                        break
                while pending:
                    chunk, future = pending.pop(0)
                    output[chunk.channel].id.write_direct_chunk(
                        chunk.coordinate,
                        future.result(),
                        filter_mask=chunk.filter_mask,
                    )
                    following = next(remaining, None)
                    if following is not None:
                        pending.append(
                            (
                                following,
                                pool.submit(
                                    remote.fetch,
                                    following.offset,
                                    following.size,
                                ),
                            )
                        )
            result = dict(
                download_mode="hmi",
                download_seconds=time.monotonic() - started,
                downloaded_bytes=remote.bytes_received,
                source_bytes=remote.size,
                range_requests=remote.requests,
                source_etag=remote.etag,
            )
        temporary.replace(destination)
        return result
    finally:
        temporary.unlink(missing_ok=True)
