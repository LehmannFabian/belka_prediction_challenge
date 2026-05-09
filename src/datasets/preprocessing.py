from typing import Dict, Callable


from src.datasets.fingerprint import FingerprintPandasDataframeLoader
from src.models.model_names import ModelName
import pandas as pd
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.transforms.dataset_preprocessing.character_based_smiles import get_preprocessed_dataset_character_based_smiles
from src.transforms.dataset_preprocessing.chem_bert_based_smiles import get_preprocessed_dataset_chem_bert_based_smiles


def get_preprocessed_dataset_from_dataset_path_morgan_fingerprint(datasete_path: str, tokenizer: object,
                                                                      debug: bool, has_target: bool):
    with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
    ) as progress:
        progress.add_task(description="reading file...", total=None)
        dataset_df = FingerprintPandasDataframeLoader.from_parquet_file(datasete_path)

        if debug:
            dataset_df = dataset_df.head(60_000)

    return dataset_df


def get_preprocessed_dataset_from_dataset_path_chem_bert_based_smiles(datasete_path: str, tokenizer: object,
                                                                      debug: bool, has_target: bool):
    dataset_df = pd.read_parquet(datasete_path)

    if debug:
        dataset_df = dataset_df.head(60_000)

    if 'test.parquet' in datasete_path:
        dataset_df = (
            dataset_df.pivot_table(
                index="molecule_smiles",
                columns="protein_name",
                values="id",
                aggfunc="first"
            ).reset_index()
        )
        dataset_df.columns.name = None

    dataset_df = get_preprocessed_dataset_chem_bert_based_smiles(dataset_df, tokenizer, debug, has_target=has_target)

    return dataset_df


def get_preprocessed_dataset_from_dataset_path_character_based_smiles(datasete_path: str, tokenizer: object,
                                                                      debug: bool, has_target: bool):
    dataset_df = pd.read_parquet(datasete_path)

    if debug:
        dataset_df = dataset_df.head(60_000)

    if 'test.parquet' in datasete_path:
        dataset_df = (
            dataset_df.pivot_table(
                index="molecule_smiles",
                columns="protein_name",
                values="id",
                aggfunc="first"
            ).reset_index()
        )
        dataset_df.columns.name = None

    dataset_df = get_preprocessed_dataset_character_based_smiles(dataset_df, tokenizer, has_target=has_target)

    return dataset_df


model_dataset_preprocessing_dict: Dict[ModelName, Callable[[str, object, bool, bool], object]] = {
    ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_RandomForest_Classifier:
        get_preprocessed_dataset_from_dataset_path_morgan_fingerprint,
    ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_XGBoost_Classifier:
        get_preprocessed_dataset_from_dataset_path_morgan_fingerprint,
    ModelName.Character_Based_Smiles_Model:
        get_preprocessed_dataset_from_dataset_path_character_based_smiles,
    ModelName.ChemBert_Based_Smiles_Model:
        get_preprocessed_dataset_from_dataset_path_chem_bert_based_smiles
}
