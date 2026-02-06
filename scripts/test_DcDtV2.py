"""
Test script per verificare implementazione Late Fusion Model
Verifica che tutto funzioni prima di lanciare training completo
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.config_loader import load_config
from src.model import DcDtModel, DcDtModelV2, build_model


def test_imports():
    """Test 1: Verifica che tutte le importazioni funzionino"""
    print("\n" + "=" * 70)
    print("TEST 1: IMPORTAZIONI")
    print("=" * 70)

    try:
        from src.model import OpenFaceBranch, DcDtModelV2
        from src.train import Trainer
        from src.evaluate import Evaluator
        print("✅ Tutte le importazioni funzionano!")
        return True
    except Exception as e:
        print(f"❌ Errore importazioni: {e}")
        return False


def test_openface_branch():
    """Test 2: Verifica OpenFaceBranch standalone"""
    print("\n" + "=" * 70)
    print("TEST 2: OPENFACE BRANCH")
    print("=" * 70)

    from src.model import OpenFaceBranch

    # Crea branch
    branch = OpenFaceBranch(
        input_dim=49,
        #hidden_dim=128,
        output_dim=64
        #tcn_channels=[128]
    )

    # Input dummy
    batch_size = 4
    seq_len = 30
    openface_features = torch.randn(batch_size, seq_len, 49)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # Forward pass
    context, attention = branch(openface_features, mask)

    # Verifica dimensioni
    assert context.shape == (batch_size, 128), f"Context shape errato: {context.shape}"
    assert attention.shape == (batch_size, seq_len), f"Attention shape errato: {attention.shape}"

    print(f"✅ OpenFaceBranch funziona!")
    print(f"   Input:     {openface_features.shape}")
    print(f"   Context:   {context.shape}")
    print(f"   Attention: {attention.shape}")

    return True


def test_late_fusion_model():
    """Test 3: Verifica DcDtModelV2 completo"""
    print("\n" + "=" * 70)
    print("TEST 3: LATE FUSION MODEL")
    print("=" * 70)

    # Crea config di test
    class MockConfig:
        def __init__(self):
            self._config = {
                'model': {
                    'type': 'multimodal',
                    'resnet': {
                        'architecture': 'resnet34',
                        'pretrained': True,
                        'freeze_layers': True
                    },
                    'tcn': {
                        'hidden_channels': [256, 256, 256],
                        'kernel_size': 3,
                        'dropout': 0.2
                    },
                    'attention': {
                        'hidden_dim': 128
                    },
                    'openface': {
                        'input_dim': 49,
                        'hidden_dim': 128,
                        'tcn_channels': [128]
                    },
                    'fusion': {
                        'hidden_dims': [256, 128]
                    },
                    'classifier': {
                        'num_classes': 2,
                        'dropout': 0.3
                    }
                },
                'training': {
                    'device': 'cpu'
                }
            }

        def get(self, key, default=None):
            keys = key.split('.')
            value = self._config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            return value

        def __getitem__(self, key):
            return self._config[key]

    config = MockConfig()

    # Costruisci modello
    model = DcDtModelV2(config)
    model.eval()

    # Input dummy
    batch_size = 2
    seq_len = 20
    frames = torch.randn(batch_size, seq_len, 3, 224, 224)
    openface = torch.randn(batch_size, seq_len, 49)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # Forward pass
    with torch.no_grad():
        logits, attention_dict = model(frames, mask, openface)

    # Verifica dimensioni
    assert logits.shape == (batch_size, 2), f"Logits shape errato: {logits.shape}"
    assert 'video' in attention_dict, "Manca video attention"
    assert 'openface' in attention_dict, "Manca openface attention"

    print(f"✅ LateFusionModel funziona!")
    print(f"   Frames:           {frames.shape}")
    print(f"   OpenFace:         {openface.shape}")
    print(f"   Logits:           {logits.shape}")
    print(f"   Video attention:  {attention_dict['video'].shape}")
    print(f"   OF attention:     {attention_dict['openface'].shape}")

    # Test predictions
    predictions, probabilities = model.predict(frames, mask, openface)
    print(f"   Predictions:      {predictions}")
    print(f"   Probabilities:    {probabilities}")

    return True


def test_build_model():
    """Test 4: Verifica build_model con entrambi i tipi"""
    print("\n" + "=" * 70)
    print("TEST 4: BUILD_MODEL")
    print("=" * 70)

    class MockConfig:
        def __init__(self, model_type):
            self._config = {
                'model': {
                    'type': model_type,
                    'resnet': {
                        'architecture': 'resnet34',
                        'pretrained': True,
                        'freeze_layers': True
                    },
                    'tcn': {
                        'hidden_channels': [256, 256, 256],
                        'kernel_size': 3,
                        'dropout': 0.2
                    },
                    'attention': {
                        'hidden_dim': 128
                    },
                    'openface': {
                        'input_dim': 49,
                        'hidden_dim': 128,
                        'tcn_channels': [128]
                    },
                    'fusion': {
                        'hidden_dims': [256, 128]
                    },
                    'classifier': {
                        'hidden_dims': [128, 64],
                        'num_classes': 2,
                        'dropout': 0.3
                    }
                },
                'training': {
                    'device': 'cpu'
                }
            }

        def get(self, key, default=None):
            keys = key.split('.')
            value = self._config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            return value

        def __getitem__(self, key):
            return self._config[key]

    # Test video_only
    print("\n📹 Testing VIDEO-ONLY model...")
    config_video = MockConfig('video_only')
    model_video, device = build_model(config_video)
    assert isinstance(model_video, DcDtModel), "Video model dovrebbe essere DcDtModel"
    print("✅ Video-only model OK")

    # Test multimodal
    print("\n🔀 Testing Multimodal model...")
    config_fusion = MockConfig('multimodal')
    model_fusion, device = build_model(config_fusion)
    assert isinstance(model_fusion, DcDtModelV2), "Fusion model dovrebbe essere LateFusionModel"
    print("✅ Multimodal model OK")

    return True


def test_forward_with_and_without_openface():
    """Test 5: Verifica forward con e senza OpenFace features"""
    print("\n" + "=" * 70)
    print("TEST 5: FORWARD CON/SENZA OPENFACE")
    print("=" * 70)

    from src.model import DcDtModelV2

    class MockConfig:
        def __init__(self):
            self._config = {
                'model': {
                    'type': 'multimodal',
                    'resnet': {
                        'architecture': 'resnet34',
                        'pretrained': True,
                        'freeze_layers': True
                    },
                    'tcn': {
                        'hidden_channels': [256, 256, 256],
                        'kernel_size': 3,
                        'dropout': 0.2
                    },
                    'attention': {
                        'hidden_dim': 128
                    },
                    'openface': {
                        'input_dim': 49,
                        'hidden_dim': 128,
                        'tcn_channels': [128]
                    },
                    'fusion': {
                        'hidden_dims': [256, 128]
                    },
                    'classifier': {
                        'num_classes': 2,
                        'dropout': 0.3
                    }
                }
            }

        def get(self, key, default=None):
            keys = key.split('.')
            value = self._config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            return value

    config = MockConfig()
    model = DcDtModelV2(config)
    model.eval()

    # Input dummy
    batch_size = 2
    seq_len = 15
    frames = torch.randn(batch_size, seq_len, 3, 224, 224)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # Test CON OpenFace
    print("\n✅ Test CON OpenFace features:")
    openface = torch.randn(batch_size, seq_len, 49)
    with torch.no_grad():
        logits_with, attn_with = model(frames, mask, openface)
    print(f"   Logits: {logits_with.shape}")

    # Test SENZA OpenFace (fallback a zeros)
    print("\n✅ Test SENZA OpenFace features (fallback):")
    with torch.no_grad():
        logits_without, attn_without = model(frames, mask, openface_features=None)
    print(f"   Logits: {logits_without.shape}")
    print(f"   Model usa zeros per OpenFace branch")

    return True


def main():
    """Esegue tutti i test"""
    print("\n" + "=" * 70)
    print("🧪 TEST SUITE: LATE FUSION IMPLEMENTATION")
    print("=" * 70)

    tests = [
        ("Importazioni", test_imports),
        ("OpenFace Branch", test_openface_branch),
        ("Multimodal Model", test_late_fusion_model),
        ("Build Model", test_build_model),
        ("Forward with/without OpenFace", test_forward_with_and_without_openface)
    ]

    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n❌ TEST FALLITO: {name}")
            print(f"   Errore: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    # Summary
    print("\n" + "=" * 70)
    print("📊 RISULTATI TEST")
    print("=" * 70)

    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status:10} {name}")

    total = len(results)
    passed = sum(1 for _, s in results if s)

    print(f"\n{passed}/{total} test passati")

    if passed == total:
        print("\n🎉 TUTTI I TEST PASSATI!")
        print("✅ Puoi procedere con training completo")
    else:
        print("\n⚠️ ALCUNI TEST FALLITI")
        print("❌ Correggi gli errori prima di procedere")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()