"""Reed-Solomon error correction with byte-level interleaving.

The payload byte string is split round-robin into ``nchunks`` chunks (sizes
computed by :func:`watermark_core.spec.split_chunks`).  Each chunk is
protected by ``nsym`` RS parity symbols over GF(2^8) (total codeword
<= 255 bytes).  Codeword bytes are then interleaved round-robin so that a
localized burst of damage (e.g. a cropped image region or a corrupted video
segment) is spread across all chunks instead of destroying one.

Erasures are indexed against the interleaved block (the layout seen on the
wire); :func:`decode` maps them onto per-chunk indices internally.
"""

from __future__ import annotations

from dataclasses import dataclass

from reedsolo import RSCodec, ReedSolomonError

from . import spec


class ECCError(ValueError):
    pass


@dataclass
class ECCResult:
    data: bytes
    corrections: int  # symbols corrected across all chunks
    failed_chunks: int


def encode(data: bytes, nsym: int, nchunks: int) -> bytes:
    if nsym not in spec.ALLOWED_NSYM:
        raise ECCError(f"nsym {nsym} not allowed")
    if not (0 <= len(data) <= spec.MAX_PAYLOAD_BYTES):
        raise ECCError("data length out of range")
    if nchunks <= 0:
        raise ECCError("nchunks must be positive")
    sizes = spec.split_chunks(len(data), nchunks)
    if sum(sizes) != len(data):
        raise ECCError("chunk split mismatch")
    if any(s + nsym > spec.RS_CODEWORD_MAX for s in sizes):
        raise ECCError("codeword would exceed 255 bytes")

    rs = RSCodec(nsym)
    # round-robin data distribution: chunk k gets data[k::nchunks]
    chunks = [data[k::nchunks] for k in range(nchunks)]
    cws = [bytes(rs.encode(ch)) for ch in chunks]

    # interleaved codeword stream, identical walk at decode time
    out = bytearray()
    max_len = max(len(c) for c in cws) if cws else 0
    for i in range(max_len):
        for k in range(nchunks):
            if i < len(cws[k]):
                out.append(cws[k][i])
    if len(out) != len(data) + nsym * nchunks:
        raise ECCError("interleave length mismatch")
    return bytes(out)


def _layout(block: bytes, nsym: int, nchunks: int) -> tuple[list[bytes], dict[int, tuple[int, int]]]:
    """Reconstruct per-chunk codewords from the interleaved block.

    Returns (codewords, {block index: (chunk, local index)}).
    """
    data_total = len(block) - nsym * nchunks
    if data_total < 0:
        raise ECCError("codeword block too short")
    sizes = spec.split_chunks(data_total, nchunks)
    if any(s + nsym > spec.RS_CODEWORD_MAX for s in sizes):
        raise ECCError("invalid codeword layout")
    lens = [s + nsym for s in sizes]
    cws: list[bytearray] = [bytearray() for _ in range(nchunks)]
    index_map: dict[int, tuple[int, int]] = {}
    pos = 0
    max_len = max(lens)
    for i in range(max_len):
        for k in range(nchunks):
            if i < lens[k]:
                index_map[pos] = (k, i)
                cws[k].append(block[pos])
                pos += 1
    if pos != len(block):
        raise ECCError("layout consumed wrong number of bytes")
    return [bytes(c) for c in cws], index_map


def decode(
    codewords: bytes,
    nsym: int,
    nchunks: int,
    erasures: list[int] | None = None,
) -> ECCResult:
    """Decode the interleaved codeword block.

    ``erasures`` are byte indices into ``codewords`` (interleaved layout).
    Raises :class:`ECCError` if any chunk fails to decode.
    """
    if nsym not in spec.ALLOWED_NSYM:
        raise ECCError(f"nsym {nsym} not allowed")
    rs = RSCodec(nsym)
    cws, index_map = _layout(codewords, nsym, nchunks)
    data_total = len(codewords) - nsym * nchunks
    sizes = spec.split_chunks(data_total, nchunks)

    per_chunk_erasures: list[list[int]] = [[] for _ in range(nchunks)]
    for idx in erasures or []:
        loc = index_map.get(int(idx))
        if loc is not None:
            per_chunk_erasures[loc[0]].append(loc[1])

    decoded_chunks: list[bytes] = []
    corrections = 0
    failed = 0
    for k, cw in enumerate(cws):
        try:
            er = sorted(per_chunk_erasures[k])
            if er:
                decoded, _, errata = rs.decode(cw, erase_pos=er)
            else:
                decoded, _, errata = rs.decode(cw)
            corrections += len(errata)
            decoded_chunks.append(bytes(decoded[: sizes[k]]))
        except ReedSolomonError:
            failed += 1
            decoded_chunks.append(b"\x00" * sizes[k])
    if failed:
        raise ECCError(f"{failed} of {nchunks} codewords failed to decode")

    # reassemble payload in original round-robin order
    out = bytearray(data_total)
    for i in range(data_total):
        k = i % nchunks
        out[i] = decoded_chunks[k][i // nchunks]
    return ECCResult(data=bytes(out), corrections=corrections, failed_chunks=failed)
