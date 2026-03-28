import argparse
import json
import socketserver
import traceback

import torch
from torch import nn

from .common import (
    REQ_FORWARD,
    RESP_ERR,
    RESP_OK,
    decode_request,
    encode_response,
    recv_frame,
    send_frame,
    to_cpu,
    to_device,
)
from .model import load_model
from ..lightning import summarize


class ModuleRpcServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        handler_cls,
        *,
        model: nn.Module,
        device: torch.device,
        time_out: float,
        empty_cache_interval: int = 0,
    ):
        super().__init__(address, handler_cls)
        self.model = model
        self.device = device
        self.time_out = time_out
        self.empty_cache_interval = max(0, int(empty_cache_interval))
        self.served_requests = 0


class Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server: ModuleRpcServer = self.server  # type: ignore
        sock = self.request
        sock.settimeout(server.time_out)
        while True:
            try:
                req_type, payload = recv_frame(sock)
                if req_type != REQ_FORWARD:
                    raise ValueError(f"unknown request type: {req_type}")
                args, kwargs = decode_request(payload)
                args = to_device(args, server.device)
                kwargs = to_device(kwargs, server.device)
                server.model.eval()
                with torch.inference_mode():
                    out = server.model.forward(*args, **kwargs)
                out = to_cpu(out)
                send_frame(sock, RESP_OK, encode_response(out))

                server.served_requests += 1
                if (
                    server.device.type == "cuda"
                    and server.empty_cache_interval > 0
                    and server.served_requests % server.empty_cache_interval == 0
                ):
                    torch.cuda.empty_cache()
                del args, kwargs, out
            except (ConnectionError, OSError, TimeoutError):
                return
            except Exception:
                err = traceback.format_exc()
                try:
                    send_frame(sock, RESP_ERR, encode_response(err))
                except Exception:
                    return


def parse_args():
    parser = argparse.ArgumentParser("nn.Module TCP RPC server")
    parser.add_argument("--factory", type=str, required=True, help="Model factory path '<module>:<attr>'")
    parser.add_argument("--factory-kwargs", type=str, default="{}", help="JSON dict passed to factory callable")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path")
    parser.add_argument("--checkpoint-key", type=str, default=None, help="Key to extract state_dict from checkpoint")
    parser.add_argument("--strict", action="store_true", help="Load checkpoint with strict=True")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device, e.g. cpu/cuda:0")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind IP")
    parser.add_argument("--port", type=int, default=50051, help="Bind port")
    parser.add_argument("--time-out", type=float, default=30.0, help="Socket timeout (seconds)")
    parser.add_argument(
        "--empty-cache-interval",
        type=int,
        default=0,
        help="Call torch.cuda.empty_cache() every N requests (0 disables)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    factory_kwargs = json.loads(args.factory_kwargs)
    if not isinstance(factory_kwargs, dict):
        raise TypeError("--factory-kwargs must decode to a JSON object")

    device = torch.device(args.device)
    model = load_model(
        factory=args.factory,
        factory_kwargs=factory_kwargs,
        checkpoint=args.checkpoint,
        checkpoint_key=args.checkpoint_key,
        strict=args.strict,
        device=device,
    )

    server = ModuleRpcServer(
        (args.host, args.port),
        Handler,
        model=model,
        device=device,
        time_out=args.time_out,
        empty_cache_interval=args.empty_cache_interval,
    )

    print("=" * 88)
    print("RPC Server Config")
    print("-" * 88)
    print(f"Factory            : {args.factory}")
    print(f"Factory Kwargs     : {factory_kwargs}")
    print(f"Listen             : {args.host}:{args.port}")

    print(
        summarize(
            model,
            device=device,
        )
    )

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
