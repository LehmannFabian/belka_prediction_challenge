from collections.abc import Callable
from typing import Tuple

from src.datasets.general import DatasetType
from src.models.meta_data import ModelApiType
from src.models.model_names import ModelName
from src.models.morgan_fingerprint.MorganFingerprintSeparateBackboneModelsModel import \
    MorganFingerprintSeparateBackboneModelsModel, \
    create_morgan_fingerprint_separate_backbone_models_with_random_forest_classifier, \
    create_morgan_fingerprint_separate_backbone_models_with_xgboost_classifier
from src.models.transformer.byCharacter.model import create_character_based_smiles_model
from src.models.transformer.chemBert.model import create_chem_based_smiles_model

model_creation_functions_dict:dict[ModelName, Callable[[str], tuple[object, object, ModelApiType, DatasetType]]] = {
    ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_RandomForest_Classifier:
        create_morgan_fingerprint_separate_backbone_models_with_random_forest_classifier,
    ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_XGBoost_Classifier:
        create_morgan_fingerprint_separate_backbone_models_with_xgboost_classifier,
    ModelName.Character_Based_Smiles_Model : create_character_based_smiles_model,
    ModelName.ChemBert_Based_Smiles_Model: create_chem_based_smiles_model
}
