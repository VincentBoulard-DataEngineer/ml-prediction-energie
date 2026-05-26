"""
Service
"""

import pandas as pd
import bentoml

from bentoml.models import BentoModel
from validation import BuildingFeaturesIn, validate_and_build_model_row

@bentoml.service()
class BuildingConsumptionService:
    """
    Docstring pour BuildingConsumptionService
    """
    model = BentoModel("building_consumption_cb_api:latest")

    def __init__(self) -> None:  # bentoml.Model
        self.pipeline = bentoml.sklearn.load_model(self.model)

        custom_objects = self.model.custom_objects

        # Ce que le modèle attend réellement
        self.model_features = custom_objects["features"]
        self.num_feat = custom_objects["num_feat"]
        self.cat_feat = custom_objects["cat_feat"]
        self.cat_choices = custom_objects["cat_choices"]

    @bentoml.api()
    def predict(self, data: BuildingFeaturesIn) -> float:
        """
        Prediction
        """
        row = validate_and_build_model_row(
            data,
            model_features=self.model_features,
            cat_feat=self.cat_feat,
            cat_choices=self.cat_choices
        )

        df_data = pd.DataFrame([row], columns=self.model_features)
        pred = float(self.pipeline.predict(df_data)[0])
        return pred
