from unittest.mock import Mock

import pandas as pd
import pytest
from PIL import Image

from plant_pheno.inference.pipeline import (
    InatInferencePipeline,
    ObservationNotPredictableError,
)


def test_pipeline_rejects_records_without_eligible_flowering_plant(tmp_path):
    photo_path = tmp_path / "photo.jpg"
    Image.new("RGB", (8, 8)).save(photo_path)

    class Sync:
        def prepare_observation_records(self, **_kwargs):
            return pd.DataFrame(
                [
                    {
                        "observation_id": 42,
                        "uuid": "observation-uuid",
                        "ancestor_ids": [1, 2, 3],
                        "paths": [photo_path],
                    }
                ]
            )

    predictor = Mock()
    pipeline = InatInferencePipeline(sync=Sync(), predictor=predictor)

    with pytest.raises(
        ObservationNotPredictableError,
        match="No eligible flowering-plant observation",
    ):
        pipeline.execute("https://www.inaturalist.ca/observations/42")

    predictor.predict_and_log.assert_not_called()
