import datetime
import sys

import pandas as pd
import questionary
import wandb
from wandb.apis.public import Run

from src.models.model_names import ModelName
from src.models.morgan_fingerprint.MorganFingerprintSeparateBackboneModelsModel import \
    download_weights_for_morgan_fingerprint_separate_backbone_models, BackboneModelType
from src.models.transformer.byCharacter.model import download_weights_for_character_based_smiles_models
from src.models.transformer.chemBert.model import download_weights_for_chem_bert_model
from src.utils.utils import create_dir_if_not_exists
from src.wandb_settings import wandb_project_config
import pytz

import pathlib

folder_path = pathlib.Path(__file__).parent.resolve()
project_root_path = f'{folder_path}/../..'


def get_model_name_from_wandb_run(wandb_run) -> ModelName:
    if (
            (wandb_run.config["model_type"] == "MorganFingerprintSeparateBackboneModels") and
            ("backbone_model" in wandb_run.config) and
            (wandb_run.config["backbone_model"] == BackboneModelType.RandomForestClassifier.value)
    ):
        return ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_RandomForest_Classifier
    elif (
            (wandb_run.config["model_type"] == "MorganFingerprintSeparateBackboneModels") and
            ("backbone_model" in wandb_run.config) and
            (wandb_run.config["backbone_model"] == BackboneModelType.XGBoost.value)
    ):
        return ModelName.Morgan_Fingerprint_Separate_Backbone_Models_With_XGBoost_Classifier
    elif (
            (wandb_run.config["model_type"] == "CharacterBasedSmilesProteinBindingClassifier")
    ):
        return ModelName.Character_Based_Smiles_Model
    elif (
            (wandb_run.config["model_type"] == "ChemBertClassifier")
    ):
        return ModelName.ChemBert_Based_Smiles_Model
    else:
        raise Exception("Was not able to infer model name from wandb run")


def download_model_weights_from_wandb() -> tuple[str, ModelName, str, Run]:
    """
    Download weights from wandb run, which can be selected by the user through a interactive selection dialog 
    in the terminal
    Returns:
        tuple:
            0: path to the downloaded weights
            1: Model name
            2: url to the wandb run
            3: wandb run

tuple
    """
    api = wandb.Api(timeout=29)

    runs = api.runs(
        path=f'{wandb_project_config["entity"]}/{wandb_project_config["project"]}',
        order="-summary_metrics.kaggle_score",
        filters={
            "config.uses_new_validation_set": {"$eq": True}
        }
    )

    model_performance_df = pd.read_json(f'{project_root_path}/model_performances.json')

    def get_run_select_name(run):
        dt = datetime.datetime.strptime(run.createdAt, "%Y-%m-%dT%H:%M:%SZ")
        datetime_obj = dt.replace(tzinfo=pytz.UTC)
        german_tz = pytz.timezone("Europe/Berlin")
        german_datetime_obj = datetime_obj.astimezone(german_tz)
        created_at_string = german_datetime_obj.strftime("%d.%m.%Y %H:%M:%S")

        generated_submission_cross = '[ ]'
        if model_performance_df[model_performance_df['wandb_run_id'] == run.id].shape[0] >=1:
            generated_submission_cross = '[X]'

        return questionary.Choice(f'{generated_submission_cross} (created at {created_at_string}) {run.displayName}', value=run)

    cache_path = f'{project_root_path}/.cache'

    select_options = [get_run_select_name(run) for run in runs if run.state == 'finished']

    wandb_run = questionary.select(
        "For what run would you like to generate a submission?",
        choices=select_options,
        show_selected=True
    ).ask()

    if wandb_run is None:
        sys.exit()

    model_weights_folder_path = f'{cache_path}/{wandb_run.id}'

    create_dir_if_not_exists(model_weights_folder_path)

    if wandb_run.config["model_type"] == "MorganFingerprintSeparateBackboneModels":
        weights_path = download_weights_for_morgan_fingerprint_separate_backbone_models(
            run=wandb_run,
            folder_path=model_weights_folder_path
        )
    elif wandb_run.config["model_type"] == "CharacterBasedSmilesProteinBindingClassifier":
        weights_path = download_weights_for_character_based_smiles_models(
            run=wandb_run,
            folder_path=model_weights_folder_path
        )
    elif wandb_run.config["model_type"] == "ChemBertClassifier":
        weights_path = download_weights_for_chem_bert_model(
            run=wandb_run,
            folder_path=model_weights_folder_path
        )
    else:
        raise Exception('The loading of the specified model type is not supported yet')

    model_name = get_model_name_from_wandb_run(wandb_run)

    return weights_path, model_name, wandb_run.url, wandb_run
