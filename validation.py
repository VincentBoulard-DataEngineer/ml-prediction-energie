"""
Validation
"""
from typing import Dict

from bentoml.exceptions import BadInput
from pydantic import BaseModel, ConfigDict, Field

class BuildingFeaturesIn(BaseModel):
    """
    Payload attendu côté API.

    Note: l'utilisateur fournit nb_floors et on déduit gfa_per_floor.
    """
    model_config = ConfigDict(extra="forbid")

    # Features numériques
    PropertyGFATotal: float = Field(..., gt=0, description="Surface totale (GFA) (> 0)")
    NumberofBuildings: int = Field(..., ge=1, description="Nombre de bâtiments (>= 1)")
    NumberofFloors: int = Field(..., ge=1, description="Nombre d'étages (>= 1)")
    nb_sources: float = Field(..., ge=1, le=3, description="Nb de sources d'énergie (électrivité, gaz, géothermie) >= 0")
    building_age: float = Field(..., ge=0, le=500, description="Âge du bâtiment (0-500 ans)")
    Longitude: float = Field(..., ge=-122.4359581, le=-122.2361244)
    Latitude: float = Field(..., ge=47.4955136, le=47.7341657)

    # Feature catégorielle
    TypeGroup: str = Field(..., min_length=1)

def validate_and_build_model_row(
    data: BuildingFeaturesIn,
    model_features,
    cat_feat,
    cat_choices,
) -> Dict:
    """
    Validation des valeurs reçues et construction du dictionaire de données pour la prédiction
    """
    payload = data.model_dump()

    # Pour les features catégorielles, on s'assure que la valeur reçue fait partie des valeurs autorisées
    for col in cat_feat:
        allowed = cat_choices.get(col, [])
        if allowed and payload[col] not in allowed:
            raise BadInput(
                f"Valeur non autorisée {col} : {payload[col]}. "
                f"Valeurs autorisées : {allowed}"
            )

    # On s'assure qu'aucune feat ne manque dans les données reçues
    missing_features = [feat for feat in model_features if feat not in payload]
    if missing_features:
        raise BadInput(f"Champs manquants pour le modèle: {missing_features}")

    # On retourne les features du modèle dans le bon ordre
    return {feat: payload[feat] for feat in model_features}
