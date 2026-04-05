"""
Test MusicCaps Dataset
"""

import os

# Set mirror (if needed)
if 'HF_ENDPOINT' not in os.environ:
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from deepaudio.datasets.music_caps import MusicCaps


def test_basic():
    """Test basic functionality"""
    print("Test 1: Basic Loading")
    print("-" * 40)

    try:
        dataset = MusicCaps()

        print(f"✅ Dataset loaded successfully")
        print(f"   Samples: {len(dataset)}")

        # Get a sample
        sample = dataset[0]
        print(f"   Waveform shape: {sample['waveform'].shape}")
        print(f"   Caption: {sample['metadata']['caption'][:60]}...")

        return True

    except Exception as e:
        print(f"❌ Failed: {e}")
        return False


def test_dataloader():
    """Test DataLoader"""
    print("\nTest 2: DataLoader")
    print("-" * 40)

    try:
        from torch.utils.data import DataLoader

        dataset = MusicCaps()

        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=0
        )

        batch = next(iter(dataloader))
        print(f"✅ DataLoader works properly")
        print(f"   Batch waveform: {batch['waveform'].shape}")
        print(f"   Batch caption count: {len(batch['caption'])}")

        return True

    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_export():
    """Test export"""
    print("\nTest 3: Export Samples")
    print("-" * 40)

    try:
        dataset = MusicCaps()

        audio_file, caption_file = dataset.export_sample(0)
        print(f"✅ Export successful")
        print(f"   Audio: {audio_file}")
        print(f"   Caption: {caption_file}")

        return True

    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("=" * 50)
    print("MusicCaps Dataset Test")
    print("=" * 50)
    print(f"HuggingFace mirror: {os.getenv('HF_ENDPOINT', 'not set')}")
    print()

    results = []

    # Run tests
    results.append(("Basic Loading", test_basic()))
    results.append(("DataLoader", test_dataloader()))
    results.append(("Export Samples", test_export()))

    # Summary
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)

    for name, success in results:
        status = "✅ Passed" if success else "❌ Failed"
        print(f"{name}: {status}")

    all_passed = all(r[1] for r in results)

    if all_passed:
        print("\n🎉 All tests passed!")
    else:
        print("\n⚠️ Some tests failed")
