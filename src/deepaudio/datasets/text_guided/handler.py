import random
import warnings
from typing import Any, Optional, TYPE_CHECKING

from torch import Tensor

from deepaudio.protocol.dataset import AudioDataset, Bundle, MetadataKey, SampleSchema

from .protocol import Request, BundleSet

if TYPE_CHECKING:
    from deepaudio.protocol.model import Separator


class Handler:
    def __init__(
        self,
        seed: int | None = None,
        separator: Optional["Separator"] = None,
    ):
        self.rng = random.Random(seed)
        self.separator = separator

    def handle(self, request: Request, *, dataset: AudioDataset) -> BundleSet:
        message = f"request={request}, dataset={dataset.__class__.__name__}"
        primary: Bundle | None = None
        contexts: list[Bundle] | None = None
        shared_index: int | None = None
        shared_bundle: Bundle | None = None

        match request.primary_schema:
            case SampleSchema.MIXTURE:
                primary, contexts, shared_index, shared_bundle = self._handle_primary_mixture(
                    request=request,
                    dataset=dataset,
                    message=message,
                )
            case _:
                primary, contexts, shared_index, shared_bundle = self._handle_primary_default(
                    request=request,
                    dataset=dataset,
                    message=message,
                )

        if request.requires_context:
            match request.context_schema:
                case SampleSchema.DRY:
                    contexts = self._handle_context_dry(
                        request=request,
                        dataset=dataset,
                        contexts=contexts,
                        shared_index=shared_index,
                        shared_bundle=shared_bundle,
                    )

        return BundleSet(primary=primary, contexts=contexts)

    def __call__(self, request: Request, *, dataset: AudioDataset) -> Bundle:
        # Backward-compatible alias.
        return self.handle(request, dataset=dataset)

    def _handle_primary_default(
        self,
        *,
        request: Request,
        dataset: AudioDataset,
        message: str,
    ):
        index, bundle = self._sample_bundle(dataset)
        return bundle, None, None, None

    def _handle_primary_mixture(
        self,
        *,
        request: Request,
        dataset: AudioDataset,
        message: str,
    ) -> tuple[Bundle | None, list[Bundle] | None, int | None, Bundle | None]:
        match dataset.schema:
            case SampleSchema.DRY:
                primary, contexts = self._build_mixture_from_dry(
                    request=request,
                    dataset=dataset,
                    message=message,
                )
                return primary, contexts, None, None

            case SampleSchema.STACKED:
                index, bundle = self._sample_bundle(dataset)
                primary = self._build_primary_from_stacked(
                    request=request,
                    index=index,
                    bundle=bundle,
                )
                return primary, None, index, bundle

            case SampleSchema.MIXTURE:
                index, bundle = self._sample_bundle(dataset)
                primary = self._build_primary_from_mixture(
                    request=request,
                    index=index,
                    bundle=bundle,
                )
                return primary, None, index, bundle

        return None, None, None, None

    def _handle_context_dry(
        self,
        *,
        request: Request,
        dataset: AudioDataset,
        contexts: list[Bundle] | None,
        shared_index: int | None,
        shared_bundle: Bundle | None,
    ) -> list[Bundle] | None:
        match dataset.schema:
            case SampleSchema.DRY:
                if contexts is not None:
                    return contexts
                index, bundle = self._sample_bundle(dataset)
                source = bundle.metadata[MetadataKey.SOURCE]
                return [
                    self._build_context_bundle(
                        waveform=bundle.waveform,
                        metadata=bundle.metadata,
                        request=request,
                        index=index,
                        source=source,
                    )
                ]

            case SampleSchema.MIXTURE:
                index, bundle = self._get_shared_or_sampled_bundle(
                    dataset=dataset,
                    shared_index=shared_index,
                    shared_bundle=shared_bundle,
                )
                named_waveforms = self._separate(bundle.waveform)
                return self._build_contexts_from_named_waveforms(
                    named_waveforms=named_waveforms,
                    metadata=bundle.metadata,
                    request=request,
                    index=index,
                )

            case SampleSchema.STACKED:
                index, bundle = self._get_shared_or_sampled_bundle(
                    dataset=dataset,
                    shared_index=shared_index,
                    shared_bundle=shared_bundle,
                )
                named_waveforms = dataset.to_named_waveforms(bundle.waveform)
                return self._build_contexts_from_named_waveforms(
                    named_waveforms=named_waveforms,
                    metadata=bundle.metadata,
                    request=request,
                    index=index,
                )

        return contexts

    def _build_mixture_from_dry(
        self,
        *,
        request: Request,
        dataset: AudioDataset,
        message: str,
    ) -> tuple[Bundle | None, list[Bundle]]:
        source_set = set()
        contexts: list[Bundle] = []
        num_tries = 0
        num_sources = self.rng.randint(1, request.max_num_sources)

        while len(source_set) < num_sources and num_tries < request.max_num_retries:
            num_tries += 1
            index, bundle = self._sample_bundle(dataset)
            source = bundle.metadata[MetadataKey.SOURCE]
            if source in source_set:
                continue

            source_set.add(source)
            contexts.append(
                self._build_context_bundle(
                    waveform=bundle.waveform,
                    metadata=bundle.metadata,
                    request=request,
                    index=index,
                    source=source,
                )
            )

        if len(source_set) < num_sources:
            warnings.warn(
                f"Max retries reached while sampling dry sources. {message}",
                stacklevel=2,
            )

        if not contexts:
            warnings.warn(
                f"No dry sources sampled for mixture construction. {message}",
                stacklevel=2,
            )
            return None, contexts

        mixture = sum(bundle.waveform for bundle in contexts)
        peak = mixture.abs().max()
        if peak > 1:
            warnings.warn(
                f"Mixture peak out of range (peak={float(peak):.4f}). {message}",
                stacklevel=2,
            )
            mixture = mixture.clamp_(-1.0, 1.0)
        return Bundle(waveform=mixture, metadata=None), contexts

    def _build_primary_from_stacked(
        self,
        *,
        request: Request,
        index: int,
        bundle: Bundle,
    ) -> Bundle:
        mixture = bundle.waveform.sum(dim=0)
        return Bundle(
            waveform=mixture,
            metadata=self._build_metadata(bundle.metadata, request=request, index=index),
        )

    def _build_primary_from_mixture(
        self,
        *,
        request: Request,
        index: int,
        bundle: Bundle,
    ) -> Bundle:
        return Bundle(
            waveform=bundle.waveform,
            metadata=self._build_metadata(bundle.metadata, request=request, index=index),
        )

    def _build_contexts_from_named_waveforms(
        self,
        *,
        named_waveforms: dict[str, Tensor],
        metadata: dict[MetadataKey, Any] | None,
        request: Request,
        index: int | None,
    ) -> list[Bundle]:
        return [
            self._build_context_bundle(
                waveform=waveform,
                metadata=metadata,
                request=request,
                index=index,
                source=source,
            )
            for source, waveform in named_waveforms.items()
        ]

    def _build_context_bundle(
        self,
        *,
        waveform: Tensor,
        metadata: dict[MetadataKey, Any] | None,
        request: Request,
        index: int | None,
        source: str | None,
    ) -> Bundle:
        return Bundle(
            waveform=waveform,
            metadata=self._build_metadata(
                metadata,
                request=request,
                index=index,
                source=source,
            ),
        )

    def _sample_bundle(self, dataset: AudioDataset) -> tuple[int, Bundle]:
        index = self.rng.randrange(len(dataset))
        bundle = dataset[index]
        return index, bundle

    def _get_shared_or_sampled_bundle(
        self,
        *,
        dataset: AudioDataset,
        shared_index: int | None,
        shared_bundle: Bundle | None,
    ) -> tuple[int, Bundle]:
        if shared_bundle is not None:
            return shared_index, shared_bundle
        return self._sample_bundle(dataset)

    @staticmethod
    def _build_metadata(
        metadata: dict[MetadataKey, Any] | None,
        *,
        request: Request,
        index: int | None = None,
        source: str | None = None,
    ) -> dict[MetadataKey, Any] | None:
        if not request.requires_metadata:
            return None
        out: dict[MetadataKey, Any] = {}
        if metadata is not None:
            out.update(metadata)
        if index is not None:
            out[MetadataKey.INDEX] = index
        if source is not None:
            out[MetadataKey.SOURCE] = source
        return out

    def _separate(self, mixture: Tensor) -> dict[str, Tensor]:
        named_waveforms = None
        if self.separator is not None:
            named_waveforms = self.separator.forward(mixture)
        else:
            raise NotImplementedError(
                "RequestHandler._separate requires `separator` (protocol.model.Separator) "
                "when dataset sample layout is MIXTURE and sources are requested."
            )

        if len(named_waveforms) == 0:
            raise ValueError("separator returned an empty source dictionary")
        if len(set(named_waveforms.keys())) != len(named_waveforms):
            raise ValueError("separator returned duplicated source names")
        for source, waveform in named_waveforms.items():
            if not isinstance(waveform, Tensor) or waveform.ndim != 2:
                raise ValueError(
                    f"separator dict value for '{source}' must be a 2D Tensor (channels, samples)"
                )
        return named_waveforms
# EOF
