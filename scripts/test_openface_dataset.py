"""
Test OpenFace integration in dataset
"""
from src.dataset import create_dolos_fold_split

def main():
    print("="*70)
    print("TEST OPENFACE DATASET INTEGRATION")
    print("="*70)

    # Crea dataset con OpenFace
    train, val, test = create_dolos_fold_split(
        frames_dir="data/frames",
        annotation_file="data/metadata/train_dolos.xlsx",
        train_fold_path="data/splits/train_fold1.csv",
        test_fold_path="data/splits/test_fold1.csv",
        val_ratio=0.15,
        seed=42,
        max_frames=50,
        use_openface=True,
        openface_csv_dir="data/openface2"
    )

    print(f"\n✅ Dataset creati:")
    print(f"   Train: {len(train)}")
    print(f"   Val:   {len(val)}")
    print(f"   Test:  {len(test)}")

    # Test singolo sample
    print(f"\n📦 Test singolo sample...")
    sample = train[0]

    print(f"\n✅ Sample caricato:")
    print(f"   Frames shape:    {sample['frames'].shape}")
    print(f"   Label:           {sample['label']}")
    print(f"   Length:          {sample['length']}")
    print(f"   Clip name:       {sample['clip_name']}")

    if sample['openface_features'] is not None:
        print(f"   OpenFace shape:  {sample['openface_features'].shape}")
        print(f"   OpenFace range:  [{sample['openface_features'].min():.3f}, "
              f"{sample['openface_features'].max():.3f}]")
        print(f"\n✅ OPENFACE FEATURES PRESENTI!")
    else:
        print(f"   OpenFace:        None")
        print(f"\n⚠️  OpenFace features mancanti!")

    print("="*70)

    # Continua dopo "✅ OPENFACE FEATURES PRESENTI!"

    print("\n" + "=" * 70)
    print("📦 TEST BATCH LOADING")
    print("=" * 70)

    from torch.utils.data import DataLoader
    from src.dataset import collate_fn_with_padding

    loader = DataLoader(
        train,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn_with_padding,
        num_workers=0
    )

    print(f"\nCaricamento batch...")
    batch = next(iter(loader))

    # Unpack - DOVREBBE essere 6 elementi
    print(f"Elementi nel batch: {len(batch)}")

    if len(batch) == 6:
        frames, labels, lengths, mask, metadata, openface = batch
        print(f"\n✅ Batch con OpenFace caricato correttamente!")

        print(f"\n📊 Batch shapes:")
        print(f"   Frames:     {frames.shape}")
        print(f"   Labels:     {labels.shape}")
        print(f"   Lengths:    {lengths}")
        print(f"   Mask:       {mask.shape}")
        print(f"   OpenFace:   {openface.shape}")

        # Verifica dimensioni
        batch_size = frames.shape[0]
        max_len = frames.shape[1]

        assert openface.shape[0] == batch_size, f"Batch size mismatch! {openface.shape[0]} != {batch_size}"
        assert openface.shape[1] == max_len, f"Sequence length mismatch! {openface.shape[1]} != {max_len}"
        assert openface.shape[2] == 49, f"Feature dim mismatch! {openface.shape[2]} != 49"

        print(f"\n✅ TUTTE LE DIMENSIONI CORRETTE!")
        print(f"\n🎯 FASE 2 COMPLETATA CON SUCCESSO!")

    elif len(batch) == 5:
        print(f"\n❌ PROBLEMA: Batch ha solo 5 elementi invece di 6!")
        print(f"   Controlla il return di collate_fn_with_padding")
        print(f"   Deve ritornare: frames, labels, lengths, mask, metadata, openface_features")
    else:
        print(f"\n❌ PROBLEMA: Numero elementi inaspettato: {len(batch)}")

    print("=" * 70)

if __name__ == "__main__":
    main()