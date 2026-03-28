import pickle
import socket
import struct
from typing import Any

import torch
from torch import Tensor


HEADER = struct.Struct("!BQ")
REQ_FORWARD = 1
RESP_OK = 1
RESP_ERR = 2


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remain = size
    while remain > 0:
        chunk = sock.recv(remain)
        if not chunk:
            raise ConnectionError("socket closed while receiving data")
        chunks.append(chunk)
        remain -= len(chunk)
    return b"".join(chunks)


def recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = recv_exact(sock, HEADER.size)
    msg_type, size = HEADER.unpack(header)
    payload = recv_exact(sock, size)
    return msg_type, payload


def send_frame(sock: socket.socket, msg_type: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(msg_type, len(payload)))
    sock.sendall(payload)


def map_tensors(obj: Any, fn) -> Any:
    if isinstance(obj, Tensor):
        return fn(obj)
    if isinstance(obj, tuple):
        return tuple(map_tensors(v, fn) for v in obj)
    if isinstance(obj, list):
        return [map_tensors(v, fn) for v in obj]
    if isinstance(obj, dict):
        return {k: map_tensors(v, fn) for k, v in obj.items()}
    return obj


def to_device(obj: Any, device: torch.device) -> Any:
    return map_tensors(obj, lambda x: x.to(device))


def to_cpu(obj: Any) -> Any:
    return map_tensors(obj, lambda x: x.detach().cpu())


def decode_request(payload: bytes) -> tuple[tuple[Any, ...], dict[str, Any]]:
    req = pickle.loads(payload)
    if isinstance(req, tuple):
        return req, {}
    if isinstance(req, dict):
        args = tuple(req.get("args", ()))
        kwargs = dict(req.get("kwargs", {}))
        return args, kwargs
    raise TypeError("request payload must be tuple or dict with {'args','kwargs'}")


def encode_response(obj: Any) -> bytes:
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
