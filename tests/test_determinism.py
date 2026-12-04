import random

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2

from plant_pheno.config import DatasetParams
from plant_pheno.infra.seed import seed_everything, seed_worker
from plant_pheno.train.batch_sampler import MaxImagesBatchSampler


def test_seed_everything():
    seed_everything(1234, set_cuda_deterministic=False)
    py_rand1 = random.random()
    np_rand1 = np.random.rand()
    torch_rand1 = torch.rand(1).item()

    seed_everything(1234, set_cuda_deterministic=False)
    py_rand2 = random.random()
    np_rand2 = np.random.rand()
    torch_rand2 = torch.rand(1).item()

    assert py_rand1 == py_rand2
    assert np_rand1 == np_rand2
    assert torch_rand1 == torch_rand2


def test_reduce_dataset_observation_level_sampling():
    from plant_pheno.train.dataset import reduce_dataset

    # Create dummy observations with different numbers of photos
    obs_data = {
        "observation_id": list(range(100)),
        "label": [[1, 0, 0]] * 100,
        "path": [["/img1.jpg"]] * 50
        + [["/img1.jpg", "/img2.jpg", "/img3.jpg", "/img4.jpg", "/img5.jpg"]] * 50,
    }
    df = pd.DataFrame(obs_data)
    params = DatasetParams(testing_frac=0.33)

    reduced_df = reduce_dataset(df, fraction=0.33, params=params, seed=42)
    assert len(reduced_df) == 33
    # Check that both single-photo and
    # multi-photo observations are sampled proportionately
    single_photo_count = (reduced_df["path"].str.len() == 1).sum()
    multi_photo_count = (reduced_df["path"].str.len() == 5).sum()
    assert abs(single_photo_count - multi_photo_count) <= 5


def test_max_images_batch_sampler_determinism():
    bag_sizes = [2, 5, 1, 4, 3, 6, 2, 1, 5, 3]
    sampler1 = MaxImagesBatchSampler(bag_sizes, max_images=6, shuffle=True, seed=42)
    sampler2 = MaxImagesBatchSampler(bag_sizes, max_images=6, shuffle=True, seed=42)
    sampler3 = MaxImagesBatchSampler(bag_sizes, max_images=6, shuffle=True, seed=99)

    batches1 = list(sampler1)
    batches2 = list(sampler2)
    batches3 = list(sampler3)

    assert batches1 == batches2
    assert batches1 != batches3


def test_v2_transforms_worker_determinism():
    transform = v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=45),
        ]
    )

    dummy_image = torch.ones(3, 32, 32)

    # Seed worker process simulation
    torch.manual_seed(42)
    seed_worker(0)
    out1 = transform(dummy_image.clone())

    torch.manual_seed(42)
    seed_worker(0)
    out2 = transform(dummy_image.clone())

    assert torch.equal(out1, out2)
