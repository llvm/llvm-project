import io
import json
from typing import IO, List, Optional

from lldbsuite.test.tools.lldb_dap.types import RawMessage
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase
from lldbsuite.test.tools.lldb_dap.utils import DAPConnection, MessageHandler


class EchoClient:
    def __init__(self):
        self.seen_messages: List[RawMessage] = []

    def on_message(self, msg: RawMessage):
        self.seen_messages.append(msg)


class _FailingReader(io.BytesIO):
    """A reader whose reads raise `error`."""

    def __init__(self, error: Exception):
        super().__init__()
        self._error = error

    def read(self, size: Optional[int] = -1) -> bytes:
        raise self._error

    def readline(self, size: Optional[int] = -1) -> bytes:
        raise self._error


def encode(messages: List[RawMessage]) -> bytes:
    return b"".join(DAPConnection.encode_message(m) for m in messages)


class TestDAPUtils_DAPConnection(DAPTestCaseBase):
    USE_DEFAULT_DEBUG_ADAPTER = False

    def test_round_trip(self):
        expected_messages = self.get_sample_dap_log()
        reader = io.BytesIO(encode(expected_messages))
        connection = self.create_connection(reader)

        client = EchoClient()
        handler = MessageHandler(
            on_event=client.on_message,
            on_response=client.on_message,
            on_reverse_request=client.on_message,
        )
        connection.start(handler)
        # The sample log ends with the adapter closing the connection.
        self.assertFalse(connection.is_alive())

        received_messages = client.seen_messages
        self.assertEqual(len(expected_messages), len(received_messages))
        for received, expected in zip(received_messages, expected_messages):
            self.assertEqual(received, expected)

    def test_data_sent_before_the_adapter_closed_is_received(self):
        messages = self.get_sample_dap_log()
        reader = io.BytesIO(encode(messages))
        connection = self.create_connection(reader)
        connection.stop()
        self.assertFalse(connection.is_alive())

        client = EchoClient()
        handler = MessageHandler(
            on_event=client.on_message,
            on_response=client.on_message,
            on_reverse_request=client.on_message,
        )
        connection.start(handler)

        self.assertEqual(client.seen_messages, messages)

    def test_read_error_is_reported_to_on_close(self):
        error = ConnectionResetError("reset by peer")
        connection = self.create_connection(_FailingReader(error))

        closed_errors: List[Optional[Exception]] = []
        handler = MessageHandler(
            on_event=lambda m: None,
            on_response=lambda m: None,
            on_reverse_request=lambda m: None,
            on_close=closed_errors.append,
        )
        connection.start(handler)

        self.assertEqual(closed_errors, [error])
        self.assertFalse(connection.is_alive())

    def test_truncated_message_is_reported_to_on_close(self):
        encoded = DAPConnection.encode_message(
            {"type": "event", "seq": 1, "event": "initialized"}
        )
        # Cut the message in the middle of its body.
        connection = self.create_connection(io.BytesIO(encoded[:-5]))

        client = EchoClient()
        closed_errors: List[Optional[Exception]] = []
        handler = MessageHandler(
            on_event=client.on_message,
            on_response=client.on_message,
            on_reverse_request=client.on_message,
            on_close=closed_errors.append,
        )
        connection.start(handler)

        self.assertEqual(client.seen_messages, [])
        self.assertEqual(len(closed_errors), 1)
        self.assertIsInstance(closed_errors[0], EOFError)

    def test_encode_message_framing(self):
        payload = {"type": "request", "seq": 1, "command": "initialize"}
        data = DAPConnection.encode_message(payload)
        header, _, body = data.partition(b"\r\n\r\n")
        self.assertTrue(header.startswith(b"Content-Length:"))
        content_length = int(header.split(b":")[1].strip())
        self.assertEqual(content_length, len(body))
        self.assertEqual(json.loads(body), payload)

    def test_encode_message_round_trips(self):
        payload = {"nested": {"a": 1, "b": [1, 2, 3]}}
        _, _, body = DAPConnection.encode_message(payload).partition(b"\r\n\r\n")
        self.assertEqual(json.loads(body), payload)

    @staticmethod
    def create_connection(reader: IO[bytes]) -> DAPConnection:
        return DAPConnection("conn0", reader, io.BytesIO())

    def get_sample_dap_log(self) -> List[dict]:
        message_log = self.getSourcePath("sample_dap_log.json")
        with open(message_log, "r", encoding="utf-8") as file:
            raw_events = json.loads(file.read())
        return raw_events
