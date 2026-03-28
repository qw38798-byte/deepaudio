from deepaudio.utils.rpc import remote_forward


class RemoteWrapper:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 50051,
        time_out: float = 30.
    ):
        self.host = host
        self.port = port
        self.time_out = time_out

    def forward(self, *args, **kwargs):
        return remote_forward(
            host=self.host,
            port=self.port,
            *args,
            **kwargs,
            time_out=self.time_out,
        )
# EOF