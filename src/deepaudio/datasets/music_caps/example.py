"""
MusicCaps Dataset Example Script

Demonstrates how to use the MusicCaps dataset (based on HuggingFace datasets)
"""

import torch
from torch.utils.data import DataLoader

from deepaudio.datasets.music_caps import MusicCaps


def example_basic_usage():
    """Basic usage example"""
    print("=" * 50)
    print("MusicCaps Basic Usage Example")
    print("=" * 50)

    # Create dataset (will auto-download)
    print("\n📥 Loading MusicCaps dataset...")
    dataset = MusicCaps()

    print(f"✅ Dataset loaded: {len(dataset)} samples")

    # Random sample 3
    print(f"\n🎵 Random sampling 3 samples:")
    for i in range(3):
        sample = dataset[i]
        print(f"\nSample {i + 1}:")
        print(f"  Waveform shape: {sample['waveform'].shape}")
        print(f"  Caption: {sample['metadata']['caption'][:80]}...")
        print(f"  Tags: {', '.join(sample['metadata']['aspect_list'][:3])}...")


def example_dataloader():
    """DataLoader usage example"""
    print("\n" + "=" * 50)
    print("MusicCaps DataLoader Example")
    print("=" * 50)

    # Create dataset
    dataset = MusicCaps()

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0  # May need to set to 0 on Windows
    )

    # Get a batch
    print(f"\n📦 Getting a batch:")
    batch = next(iter(dataloader))

    print(f"  Waveform shape: {batch['waveform'].shape}")  # (B, 1, samples)
    print(f"  Number of captions: {len(batch['caption'])}")

    # Print first sample
    print(f"\nFirst sample:")
    print(f"  Waveform: {batch['waveform'][0].shape}")
    print(f"  Caption: {batch['caption'][0][:80]}...")


def example_training_loop():
    """Training loop example"""
    print("\n" + "=" * 50)
    print("MusicCaps Training Loop Example")
    print("=" * 50)

    # Create dataset
    dataset = MusicCaps()

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    # Simulate training loop
    print(f"\n🏋️ Simulating training (2 epochs):")

    for epoch in range(2):
        print(f"\nEpoch {epoch + 1}:")

        for i, batch in enumerate(dataloader):
            if i >= 3:  # Only show first 3 batches
                break

            waveforms = batch['waveform']  # (B, 1, samples)
            captions = batch['caption']    # list of str

            print(f"  Batch {i + 1}:")
            print(f"    Waveform: {waveforms.shape}")
            print(f"    Caption: {captions[0][:60]}...")

            # Your training code here
            # loss = model(waveforms, captions)
            # loss.backward()
            # optimizer.step()


def example_export_samples():
    """Export samples example"""
    print("\n" + "=" * 50)
    print("Export MusicCaps Samples")
    print("=" * 50)

    # Create dataset
    dataset = MusicCaps()

    # Export 3 samples
    print(f"\n💾 Exporting 3 samples...")

    for i in range(3):
        try:
            audio_file, caption_file = dataset.export_sample(i)
            with open(caption_file, 'r', encoding='utf-8') as f:
                caption = f.read()

            print(f"\nSample {i + 1}:")
            print(f"  File: {audio_file.name}")
            print(f"  Caption: {caption[:80]}...")
        except Exception as e:
            print(f"  ❌ Failed to export sample {i + 1}: {e}")

    print(f"\n✅ Export complete!")


def example_streaming_mode():
    """Streaming mode example"""
    print("\n" + "=" * 50)
    print("MusicCaps Streaming Mode")
    print("=" * 50)

    # Use streaming mode (not saved to disk)
    print("\n🌊 Using streaming download mode...")
    dataset = MusicCaps(streaming=True)

    print(f"✅ Dataset loaded: {len(dataset)} samples")

    # Use normally
    sample = dataset[0]
    print(f"\nSample 0:")
    print(f"  Waveform: {sample['waveform'].shape}")
    print(f"  Caption: {sample['metadata']['caption'][:80]}...")


def example_text_to_audio():
    """Text-to-audio task example"""
    print("\n" + "=" * 50)
    print("MusicCaps Text-to-Audio Task Example")
    print("=" * 50)

    # Create dataset
    dataset = MusicCaps()

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    print(f"\n🎵 Text-to-audio training example:")

    for batch in dataloader:
        waveforms = batch['waveform']  # (B, 1, samples)
        captions = batch['caption']    # list of str

        print(f"\nBatch:")
        print(f"  Text: {captions[0][:60]}...")
        print(f"  Audio: {waveforms[0].shape}")

        # Your model training
        # text_features = text_encoder(captions)
        # generated_audio = audio_model(text_features)
        # loss = reconstruction_loss(generated_audio, waveforms)

        break  # Only show one batch


if __name__ == '__main__':
    import sys

    # Select example
    examples = {
        'basic': example_basic_usage,
        'dataloader': example_dataloader,
        'training': example_training_loop,
        'export': example_export_samples,
        'streaming': example_streaming_mode,
        'text2audio': example_text_to_audio,
    }

    if len(sys.argv) > 1:
        example_name = sys.argv[1]
    else:
        example_name = 'basic'

    if example_name in examples:
        examples[example_name]()
    else:
        print(f"Available examples: {', '.join(examples.keys())}")
        print(f"Usage: python example.py [{{{'|'.join(examples.keys())}}}]")
        print(f"\nExamples:")
        print(f"  python example.py basic       # Basic usage")
        print(f"  python example.py dataloader  # DataLoader usage")
        print(f"  python example.py training    # Training loop")
        print(f"  python example.py export      # Export samples")
        print(f"  python example.py streaming   # Streaming download")
        print(f"  python example.py text2audio  # Text-to-audio task")
