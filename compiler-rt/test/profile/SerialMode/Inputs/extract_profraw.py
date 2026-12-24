#!/usr/bin/env python3

import argparse
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

# Coverage pattern groups to names:
# 1 - filename
# 2 - offset
# 3 - seq_num
# 4 - chunk_no
# 5 - chunk_total
# 6 - compression
# 7 - data
CONSOLE_COVERAGE_RE_PATTERN: Final[str] = (
    r"\[(?P<filename>[^:]+\.profraw):(?P<offset>[0-9a-f]{1,16})"
    r"(?::con:(?P<seq_num>\d+)"
    r"(?::(?P<chunk_no>\d+)/(?P<chunk_total>\d+))?)?"
    r"(?::(?P<compression>zlib))?"
    r"\]:\s*(?P<data>[0-9a-f ]+)$"
)


@dataclass
class ParsedConsoleLine:
    """
    Dataclass with parsed line from console coverage log.

    Attributes:
        artifact_name (str): name of the artifact.
        data_offset (int): offset from the coverage line header.
        continuous_seq (int | None): sequence number for continuous format.
        chunk_no (int | None): chunk number for continuous format.
        chunk_total (int | None): total number of chunks for continuous format.
        is_compressed (bool): whether the data is compressed.
        data_chunk (bytearray): raw data chunk.
    """

    artifact_name: str
    data_offset: int
    continuous_seq: int | None
    chunk_no: int | None
    chunk_total: int | None
    is_compressed: bool
    data_chunk: bytearray


@dataclass
class ArtifactData:
    """
    Dataclass for storing coverage artifact data.

    Attributes:
        content (bytearray): the binary content of the coverage artifact.
        is_compressed (bool): flag indicating whether the content \
is compressed.
    """

    content: bytearray
    is_compressed: bool

    def get_uncompressed_content(self) -> bytearray:
        """
        Get the uncompressed content of the artifact.

        Returns:
            bytearray: the uncompressed content of the artifact. \
If the artifact was not compressed, returns the original content.
        """
        if self.is_compressed:
            return bytearray(zlib.decompress(bytes(self.content)))
        return self.content


@dataclass
class ContinuousSeqData:
    """
    Dataclass for storing continuous sequence.

    Sequence is a data transmitted in continuous console coverage mode. \
The first sequence contains the full profraw file (snapshot). \
Subsequent sequences contain only the diff relative to the previous one and \
must be applied sequentially to the original snapshot to form the final \
coverage artifact.

    Due to the size of the sequence and limitations imposed by console \
output, each sequence is split into a certain number of chunks, \
with each chunk output as a separate line.

    Attributes:
        is_compressed (bool): whether the data is compressed.
        chunk_total (int): expected number of chunks in this sequence.
        chunks (dict[int, tuple[int, bytearray]]): dictionary of chunk \
numbers and tuples with payload offsets and payload data.
    """

    is_compressed: bool
    chunk_total: int
    chunks: dict[int, tuple[int, bytearray]] = field(default_factory=dict)


def parse_console_line(
    line: str, re_pattern: re.Pattern[str]
) -> ParsedConsoleLine | None:
    """
    Parse a single line from console coverage log using given regexp.

    Parameters:
        line (str): a single line from the console log.
        re_pattern (Pattern[str]): compiled re pattern to match the line.

    Returns:
        ParsedConsoleLine | None: parsed data or None if line doesn't \
match pattern.
    """
    m = re_pattern.search(line)
    if not m:
        return None

    # Get artifact name, offset, continuous flag, chunk number,
    # total chunks number, compression flag and data from regexp groups.
    artifact_name = m.group("filename")
    # Cast current data chunk offset to int from hex string
    data_offset = int(m.group("offset"), 16)

    # Check if continuous format flag is present
    continuous_seq = int(v) if (v := m.group("seq_num")) else None
    # Get the current chunk number if the line is in continuous format
    chunk_no = int(v) if (v := m.group("chunk_no")) is not None else None
    # Get the total chunks number if the line is in continuous format
    chunk_total = int(v) if (v := m.group("chunk_total")) is not None else None
    # Check if the current data chunk is compressed
    is_compressed = m.group("compression") is not None

    # Get data in hex format from the given line
    # And transform it to bytearray
    data_chunk_hex = m.group("data").replace(" ", "")
    data_chunk = bytearray.fromhex(data_chunk_hex)

    return ParsedConsoleLine(
        artifact_name=artifact_name,
        data_offset=data_offset,
        continuous_seq=continuous_seq,
        chunk_no=chunk_no,
        chunk_total=chunk_total,
        is_compressed=is_compressed,
        data_chunk=data_chunk,
    )


def handle_chunk(
    parsed_line: ParsedConsoleLine,
    parsed_artifacts: dict[str, ArtifactData],
    continuous_payloads: dict[tuple[str, int], ContinuousSeqData],
):
    """
    Parse console line and handle coverage data using standard or continuous \
handlers.

    Parameters:
        parsed_line (ParsedConsoleLine): parsed console line data.
        parsed_artifacts (dict[str, ArtifactData]): dictionary to store \
parsed artifacts.
        continuous_payloads (dict[tuple[str, int], ContinuousSeqData]): \
dictionary to store continuous sequence data.
    """
    # Check if the line is not in continuous mode
    if parsed_line.continuous_seq is None:
        # Parse the line in standard format
        _handle_standard_chunk(
            parsed_line=parsed_line,
            parsed_artifacts=parsed_artifacts,
        )
    else:
        # Parse the line in continuous format
        _handle_continuous_chunk(
            parsed_line=parsed_line,
            continuous_payloads=continuous_payloads,
        )


def _handle_standard_chunk(
    parsed_line: ParsedConsoleLine,
    parsed_artifacts: dict[str, ArtifactData],
) -> None:
    """
    Handle coverage data in standard format.

    In this format, offset represents position within final artifact content.

    Parameters:
        parsed_line (ParsedConsoleLine): parsed console line data.
        parsed_artifacts (dict[str, ArtifactData]): dictionary to store \
parsed artifacts.

    Raises:
        RuntimeError: if data integrity check fails.
    """

    artifact_name = parsed_line.artifact_name
    current_data_chunk_offset = parsed_line.data_offset

    if artifact_name not in parsed_artifacts:
        if current_data_chunk_offset == 0:
            # Create ArtifactData with empty content on artifact start
            parsed_artifacts[artifact_name] = ArtifactData(
                content=bytearray(),
                is_compressed=parsed_line.is_compressed,
            )
        else:
            raise RuntimeError(
                f"Wrong data for {artifact_name}: "
                + "data starts with non-zero offset"
            )

    artifact_data = parsed_artifacts[artifact_name]
    parsed_data_len = len(artifact_data.content)

    # Raise error if offset is wrong
    if current_data_chunk_offset != parsed_data_len:
        raise RuntimeError(
            f"Wrong data for {artifact_name}: parsed {parsed_data_len} bytes, "
            + f"but offset is {current_data_chunk_offset}"
        )

    # Raise error if already parsed artifact compression flag
    # mismatches incoming artifact data compression flag
    if artifact_data.is_compressed != parsed_line.is_compressed:
        raise RuntimeError(
            f"Compression flag mismatch for standard artifact {artifact_name}"
        )

    # Append parsed data chunk to artifact
    artifact_data.content.extend(parsed_line.data_chunk)


def _handle_continuous_chunk(
    parsed_line: ParsedConsoleLine,
    continuous_payloads: dict[tuple[str, int], ContinuousSeqData],
) -> None:
    """
    Handle coverage data in continuous format.

    Determine chunk number, its data and save it to corresponding \
artifact with the corresponding sequence number.

    In continuous format:
    - offset from header is offset inside payload, not final profraw.
    - chunk_no/chunk_total are mandatory for continuous lines.

    Parameters:
        parsed_line (ParsedConsoleLine): parsed console line data.
        continuous_payloads (dict[tuple[str, int], ContinuousSeqData]): \
dictionary to store continuous sequence data.

    Raises:
        RuntimeError: if required fields are missing or data integrity is \
violated.
    """

    artifact_name = parsed_line.artifact_name
    seq = parsed_line.continuous_seq

    # Raise error if the line not in continuous mode
    if seq is None:
        raise RuntimeError(
            "Attempt to handle continuous data chunk "
            + f"with seq=None for {artifact_name}"
        )

    # Raise error if the continuous line does not have chunk number
    # or total chunks number
    if parsed_line.chunk_no is None or parsed_line.chunk_total is None:
        raise RuntimeError(
            f"Continuous line for {artifact_name} "
            + f"seq={seq} has no chunk counters"
        )

    # Collect and store data for each artifact and each sequence separately.
    key = (artifact_name, seq)
    chunk_no = parsed_line.chunk_no
    chunk_total = parsed_line.chunk_total

    if key not in continuous_payloads:
        # Create an empty ContinuousSeqData if it is a new sequence.
        continuous_payloads[key] = ContinuousSeqData(
            is_compressed=parsed_line.is_compressed,
            chunk_total=chunk_total,
        )

    # Get data object for the current sequence number
    seq_data = continuous_payloads[key]

    # Raise error if the total chunks number for already
    # started artifact and sequence mismatches currently parsed
    # total chunks number for the same artifact sequence
    if seq_data.chunk_total != chunk_total:
        raise RuntimeError(
            f"Continuous chunk total mismatch for {artifact_name} seq={seq}: "
            + f"{seq_data.chunk_total} != {chunk_total}"
        )

    # Raise error if already started artifact and sequence compression flag
    # mismatches incoming compression flag
    if seq_data.is_compressed != parsed_line.is_compressed:
        raise RuntimeError(
            f"Continuous compression mismatch for {artifact_name} seq={seq}"
        )

    # Raise error if this chunk number has already been parsed
    if chunk_no in seq_data.chunks:
        raise RuntimeError(
            f"Duplicate continuous chunk for {artifact_name} "
            + f"seq={seq} chunk={chunk_no}"
        )

    # Save the parsed chunk number data to already started
    # artifact and sequence chunks
    seq_data.chunks[chunk_no] = (
        parsed_line.data_offset,
        parsed_line.data_chunk,
    )


def assemble_continuous_artifacts(
    parsed_artifacts: dict[str, ArtifactData],
    continuous_payloads: dict[tuple[str, int], ContinuousSeqData],
) -> None:
    """
    Assemble continuous artifacts and save them to parsed artifacts.

    Parameters:
        parsed_artifacts (dict[str, ArtifactData]): dictionary to store \
parsed artifacts.
        continuous_payloads (dict[tuple[str, int], ContinuousSeqData]): \
dictionary of continuous sequence data.
    """
    # Collect all names of continuous artifacts
    artifact_names = {name for name, _ in continuous_payloads}

    # Iterate over each continuous artifact
    for artifact_name in artifact_names:
        # Start assembly from the first sequence (snapshot)
        seq = 1
        base_key = (artifact_name, seq)

        # Raise error if it does not have snapshot but has next sequences
        if base_key not in continuous_payloads:
            raise RuntimeError(
                f"No complete base snapshot for {artifact_name}"
            )

        # Start assembly of the artifact.
        # First, collect the snapshot at sequence 1.
        # Then apply next sequences to the collected data.
        # Sequences will be applied to a specific artifact until
        # all found sequences have been applied, or until the first
        # invalid sequence is encountered.
        while True:
            # Key to get chunks for the specific artifact and sequence
            key = (artifact_name, seq)
            # Stop if all found sequences of the artifact are applied
            if key not in continuous_payloads:
                break

            # Get collected chunks for the current artifact and sequence
            seq_data = continuous_payloads[key]

            try:
                # Get the whole sequence from its chunks
                payload = _assemble_one_continuous_seq(
                    artifact_name=artifact_name,
                    seq=seq,
                    seq_data=seq_data,
                )
            except RuntimeError as e:
                if seq == 1:
                    # Raise error if artifact snapshot data is incomplete
                    # (not all chunks collected)
                    raise RuntimeError(
                        f"No complete snapshot for {artifact_name}: {e}"
                    )
                else:
                    # Raise error if the current sequence is not complete
                    raise RuntimeError(
                        f"Failed to assemble {artifact_name} seq={seq}: {e}"
                    )

            # Create an empty artifact in parsed artifacts
            # if its assembly just started.
            # seq_data may be compressed, but will be decompressed when
            # the sequence is assembled. Therefore, ArtifactData always
            # contains data in decompressed format.
            if artifact_name not in parsed_artifacts:
                parsed_artifacts[artifact_name] = ArtifactData(
                    content=bytearray(),
                    is_compressed=False,
                )

            # Get the current artifact data
            blob = parsed_artifacts[artifact_name].content

            # Apply current sequence to previous artifact data
            # and raise error if it was unsuccessful
            try:
                blob = _apply_payload(blob, payload)
                # Overwrite saved artifact data with the freshly applied
                # sequence
                parsed_artifacts[artifact_name].content = blob
            except RuntimeError as e:
                raise RuntimeError(
                    f"Failed to apply payload for {artifact_name} "
                    + f"seq={seq}: {e}"
                )

            # Apply next sequence
            seq += 1


def _assemble_one_continuous_seq(
    artifact_name: str,
    seq: int,
    seq_data: ContinuousSeqData,
) -> bytearray:
    """
    Assemble data for one continuous sequence from chunks.

    Parameters:
        artifact_name (str): name of the artifact.
        seq (int): sequence number.
        seq_data (ContinuousSeqData): data for this sequence.

    Returns:
        bytearray: assembled data.

    Raises:
        RuntimeError: if chunks are missing or have incorrect offsets.
    """
    # Raise an error if current sequence is incomplete
    if len(seq_data.chunks) != seq_data.chunk_total:
        raise RuntimeError(
            f"Missing chunks for {artifact_name} seq={seq}. "
            + f"These chunks were not found: {
                [
                    i
                    for i in range(1, seq_data.chunk_total + 1)
                    if i not in seq_data.chunks
                ]
            } "
            + f"(expected number of chunks is {seq_data.chunk_total})"
        )

    data = bytearray()
    expected_offset = 0

    # Assemble complete sequence data from its chunks
    for chunk_idx in range(1, seq_data.chunk_total + 1):
        # Raise an error if a chunk of this sequence is lost
        if chunk_idx not in seq_data.chunks:
            raise RuntimeError(
                f"Missing chunk for {artifact_name} seq={seq} "
                + f"chunk={chunk_idx}."
            )

        chunk_offset, chunk_data = seq_data.chunks[chunk_idx]

        # Raise an error if the current chunk starts from the wrong offset
        if chunk_offset != expected_offset:
            raise RuntimeError(
                f"Wrong payload offset for {artifact_name} "
                + f"seq={seq} chunk={chunk_idx}. "
                + f"chunk offset: {chunk_offset}, expected: {expected_offset}."
            )

        data.extend(chunk_data)
        expected_offset += len(chunk_data)

    # Uncompress sequence data if it was compressed
    if seq_data.is_compressed:
        try:
            data = bytearray(zlib.decompress(bytes(data)))
        except zlib.error as e:
            raise RuntimeError(
                "Failed to decompress continuous payload "
                + f"for {artifact_name} seq={seq}: {e}"
            ) from e

    return data


def _apply_payload(blob: bytearray, payload: bytearray) -> bytearray:
    """
    Apply payload records to the artifact blob.

    Each record in payload consists of:
    - offset_len (1 byte)
    - size_len (1 byte)
    - offset (offset_len bytes)
    - size (size_len bytes)
    - data (size bytes)

    The data is written at the specified offset within blob.

    Parameters:
        blob (bytearray): target artifact blob to modify.
        payload (bytearray): payload containing records to apply.

    Returns:
        bytearray: modified blob after applying payload records.

    Raises:
        RuntimeError: if payload is malformed or offset exceeds blob \
boundaries.
    """
    pos = 0

    # Read data records in format:
    # 1 byte -- offset_len
    # 1 byte -- size_len
    # <offset_len> bytes - offset
    # <size_len> bytes - payload_size
    # <payload_size> bytes - payload
    while pos < len(payload):
        # Read header
        offset_len = payload[pos]
        pos += 1
        size_len = payload[pos]
        pos += 1

        rec_offset = int.from_bytes(
            payload[pos : pos + offset_len], byteorder="little"
        )
        pos += offset_len

        rec_size = int.from_bytes(
            payload[pos : pos + size_len], byteorder="little"
        )
        pos += size_len

        end = pos + rec_size
        if end > len(payload):
            raise RuntimeError("Payload is truncated: data out of bounds")

        # Read data itself
        rec_data = payload[pos:end]
        pos = end

        if rec_offset > len(blob):
            raise RuntimeError("Record offset is bigger than current blob len")

        # Apply record data to artifact blob
        rec_end = rec_offset + rec_size
        if rec_end > len(blob):
            blob.extend(bytearray(rec_end - len(blob)))

        blob[rec_offset:rec_end] = rec_data

    return blob


def write_parsed_artifacts(
    parsed_artifacts: dict[str, ArtifactData],
):
    """
    Write parsed artifacts to files.

    Create directories as needed and write each artifact to its file.

    Parameters:
        parsed_artifacts (dict[str, ArtifactData]): dictionary of parsed \
artifacts.

    Raises:
        RuntimeError: if decompression or writing fails.
    """
    for artifact_name, artifact_data in parsed_artifacts.items():
        # Prepare and create a path for artifact
        artifact_path = Path(artifact_name)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

        # Uncompress artifact if needed
        try:
            content = artifact_data.get_uncompressed_content()
        except zlib.error as e:
            raise RuntimeError(
                f"Failed to decompress {artifact_name}: {e}"
            ) from e

        if not content:
            raise RuntimeError(f"Empty content for {artifact_name}")

        # Save artifact to file
        try:
            with open(artifact_path, "wb") as artifact_file:
                bytes_written = artifact_file.write(content)
        except OSError as e:
            raise RuntimeError(
                f"Failed to open/write file {artifact_name}: {e}"
            ) from e

        if bytes_written != len(content):
            raise RuntimeError(
                f"Incomplete write ({bytes_written}/{len(content)}) "
                + f"to file {artifact_name}"
            )


@dataclass
class Args(argparse.Namespace):
    artifacts_count: int = 1
    compression_expected: bool = False


def parse_args() -> Args:
    parser = argparse.ArgumentParser()

    _ = parser.add_argument(
        "artifacts_count",
        nargs="?",
        default=1,
        type=int,
        help="expected artifacts count",
    )

    _ = parser.add_argument(
        "-z",
        "--compression_expected",
        action="store_true",
        help="expect compressed artifacts",
    )

    return parser.parse_args(namespace=Args())


def run(args: Args):
    re_pattern = re.compile(CONSOLE_COVERAGE_RE_PATTERN)
    parsed_artifacts: dict[str, ArtifactData] = {}
    continuous_payloads: dict[tuple[str, int], ContinuousSeqData] = {}

    for line in sys.stdin:
        if parsed_line := parse_console_line(line.rstrip(), re_pattern):
            if parsed_line.is_compressed != args.compression_expected:
                raise RuntimeError(
                    "Found compressed chunk "
                    + "while compression is not expected"
                    if parsed_line.is_compressed
                    else "Found not compressed chunk "
                    + "while compression is expected"
                )

            handle_chunk(
                parsed_line=parsed_line,
                parsed_artifacts=parsed_artifacts,
                continuous_payloads=continuous_payloads,
            )

    # Assemble every found continuous artifacts (if any)
    assemble_continuous_artifacts(
        parsed_artifacts=parsed_artifacts,
        continuous_payloads=continuous_payloads,
    )

    if len(parsed_artifacts) != args.artifacts_count:
        raise RuntimeError(
            "Artifacts count mismatch: expected {args.artifacts_count}, "
            + f"found {len(parsed_artifacts)}"
        )

    # Write parsed artifacts to files
    write_parsed_artifacts(parsed_artifacts=parsed_artifacts)


def main() -> int:
    args = parse_args()

    try:
        run(args)
    except RuntimeError as e:
        print(f"Failed to extract artifacts: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
