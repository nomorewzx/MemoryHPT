from egomimic.rldb.zarr.zarr_dataset_multi import ZarrDataset


def test_only_explicit_resnet_feature_cache_keeps_float16():
    dataset = object.__new__(ZarrDataset)
    dataset.metadata = {
        "features": {
            "images.front_1": {
                "dtype": "float16",
                "names": ["feature_instance", "spatial_token", "channel"],
                "semantics": "ImageNet ResNet18 layer4 spatial backbone features",
            },
            "some_other_float16_array": {
                "dtype": "float16",
                "names": ["value"],
                "semantics": "ordinary sensor data",
            },
        }
    }

    assert dataset._detect_preserve_float16_keys() == {"images.front_1"}
