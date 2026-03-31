import pickle
import socket
from typing import Any

from .common import REQ_FORWARD, RESP_ERR, recv_frame, send_frame


def remote_forward(
    host: str,
    port: int,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    time_out: float = 30.0,
):
    if kwargs is None:
        kwargs = {}
    payload = pickle.dumps({"args": args, "kwargs": kwargs}, protocol=pickle.HIGHEST_PROTOCOL)
    with socket.create_connection((host, int(port)), timeout=time_out) as sock:
        sock.settimeout(time_out)
        send_frame(sock, REQ_FORWARD, payload)
        resp_type, resp_payload = recv_frame(sock)
    result = pickle.loads(resp_payload)
    if resp_type == RESP_ERR:
        raise RuntimeError(f"remote forward failed:\n{result}")
    return result
