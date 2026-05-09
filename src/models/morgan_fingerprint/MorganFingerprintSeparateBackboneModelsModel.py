from enum import Enum
from typing import Tuple, Dict

from sklearn.base import BaseEstimator
import dask.dataframe as dd
import joblib
from tqdm import tqdm
import numpy as np
import pandas as pd

from src.datasets.general import ProteinName, DatasetType
from src.models.meta_data import ModelApiType

pd.options.mode.copy_on_write = True
from sklearn.ensemble import RandomForestClassifier
import os
from rich.progress import Progress, SpinnerColumn, TextColumn
from os.path import normpath
import xgboost as xgb


class BackboneModelType(Enum):
    MajorityBaseline = "MajorityBaseline"
    RandomForestClassifier = "RandomForestClassifier"
    XGBoost = "XGBoost"


class MorganFingerprintSeparateBackboneModelsModel:
    def __init__(self, model: BaseEstimator, backbone_model_init_args: dict[str, dict] = None) -> None:

        self._model = model
        self._model_dict = {}
        self._df_dict = {}
        self.protein_name = [ProteinName.BRD4.value, ProteinName.HSA.value, ProteinName.sEH.value]
        self._threshold = 0.5

        if backbone_model_init_args is None:
            backbone_model_init_args = {protein: {} for protein in self.protein_name}

        self._backbone_model_init_args = backbone_model_init_args

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Train the model.

        Parameters:
        -------------
        train_df: Dask Dataframe with coloumns ["protein_name","binds","molecule_fp"]
        -------------
        """

        for protein in tqdm(self.protein_name):
            self._model_dict[protein] = self._model(n_jobs=-1, verbose=True, **self._backbone_model_init_args[protein])

            y = np.stack(train_df[f'binds_{protein}'].to_numpy())
            X = np.stack(train_df['molecule_fp'].to_numpy())

            fit_args = {}
            if val_df is not None:
                X_val = np.stack(val_df['molecule_fp'].to_numpy())
                y_val = np.stack(val_df[f'loss_binds_{protein}'].to_numpy())
                fit_args["eval_set"] = [(X_val, y_val)]

            self._model_dict[protein].fit(X=X, y=y, **fit_args)

    def predict_proba(self, data: pd.DataFrame, separate_row_for_each_protein_name: bool = False) -> Dict[
                                                                                                         str, np.ndarray] | np.ndarray:
        """
        Predicts class probabilities.

        Parameters:
        -------------
        data: Pandas Dataframe
            when parameter separate_row_for_each_protein_name is set to True
                columns ["protein_name", "molecule_fp"]
            when parameter separate_row_for_each_protein_name is set to False:
                columns ["molecule_fp"]
        separate_row_for_each_protein_name: bool
            Whether a row represents a protein name or not.
            If set to True, this method will return the binding probabilities for the protein specified in the column protein name for each row.

            If set to False, this method will return the binding probabilities for all three protein names for each row.
        -------------
        Returns:
            If separate_row_for_each_protein_name is True
                ndarray
                    A list of predicted class probabilities for the input data.
            If separate_row_for_each_protein_name is False
                dict
                    predict_proba_brd4": ndarray
                    predict_proba_hsa": ndarray
                    predict_proba_seh": ndarray

        """

        if separate_row_for_each_protein_name:
            data['predict_proba'] = -1.
            brd4_idxs = data["protein_name"] == 'BRD4'
            hsa_idxs = data["protein_name"] == 'HSA'
            seh_idxs = data["protein_name"] == 'sEH'

            numpy_brd4 = np.stack(data.loc[brd4_idxs]['molecule_fp'].to_numpy())
            numpy_hsa = np.stack(data.loc[hsa_idxs]['molecule_fp'].to_numpy())
            numpy_seh = np.stack(data.loc[seh_idxs]['molecule_fp'].to_numpy())

            predictions_brd4 = self._model_dict["BRD4"].predict_proba(numpy_brd4)
            predictions_hsa = self._model_dict["HSA"].predict_proba(numpy_hsa)
            predictions_seh = self._model_dict["sEH"].predict_proba(numpy_seh)

            data.loc[brd4_idxs, 'predict_proba'] = predictions_brd4[:, 1]
            data.loc[hsa_idxs, 'predict_proba'] = predictions_hsa[:, 1]
            data.loc[seh_idxs, 'predict_proba'] = predictions_seh[:, 1]

            return data['predict_proba'].to_numpy()

        data[f'predict_proba_{ProteinName.BRD4.value}'] = -1.
        data[f'predict_proba_{ProteinName.sEH.value}'] = -1.
        data[f'predict_proba_{ProteinName.HSA.value}'] = -1.
        numpy_brd4 = np.stack(data['molecule_fp'].to_numpy())
        numpy_hsa = np.stack(data['molecule_fp'].to_numpy())
        numpy_seh = np.stack(data['molecule_fp'].to_numpy())

        predict_proba_brd4 = self._model_dict["BRD4"].predict_proba(numpy_brd4)[:, 1]
        predict_proba_hsa = self._model_dict["HSA"].predict_proba(numpy_hsa)[:, 1]
        predict_proba_seh = self._model_dict["sEH"].predict_proba(numpy_seh)[:, 1]

        return {
            "predict_proba_brd4": predict_proba_brd4,
            "predict_proba_hsa": predict_proba_hsa,
            "predict_proba_seh": predict_proba_seh
        }

    def predict(self, data: dd.DataFrame, separate_row_for_each_protein_name: bool = False) -> Dict[str, Tuple[
        np.ndarray, np.ndarray]] | Tuple[np.ndarray, np.ndarray]:
        """
        Predicts classes with a threshold of 0.5.

        Parameters:
        -------------
        data: Dask Dataframe
            when parameter separate_row_for_each_protein_name is set to True
                columns ["protein_name", "molecule_fp"]
            when parameter separate_row_for_each_protein_name is set to False:
                columns ["molecule_fp"]
        separate_row_for_each_protein_name: bool
            Whether a row represents a protein name or not.
            If set to True, this method will return the binding prediction and binding probability for the protein specified in the column protein name for each row.

            If set to False, this method will return the prediction and binding probability for all three protein names for each row.separate_row_for_each_protein_name
        
        -------------
        Returns:
            If separate_row_for_each_protein_name is True
                tuple:
                    (class_predictions: ndarray, prediction_probability: ndarray)
            If separate_row_for_each_protein_name is False
                tuple:
                    0: class_predictions
                        brd4": ndarray
                        hsa": ndarray class_predictions
                        seh": ndarray class_predictions
                    1: prediction_probability's
                       brd4": ndarray
                       hsa": ndarray
                       seh": ndarray
        """
        probabilities = self.predict_proba(data, separate_row_for_each_protein_name=separate_row_for_each_protein_name)
        if separate_row_for_each_protein_name:
            return (probabilities > self._threshold).astype(int), probabilities

        probabilities = self.predict_proba(data)

        return (
            {
                "brd4": (probabilities["predict_proba_brd4"] > self._threshold).astype(int),
                "hsa": (probabilities["predict_proba_hsa"] > self._threshold).astype(int),
                "seh": (probabilities["predict_proba_seh"] > self._threshold).astype(int)
            },
            {
                "brd4": probabilities["predict_proba_brd4"],
                "hsa": probabilities["predict_proba_hsa"],
                "seh": probabilities["predict_proba_seh"]
            }
        )

    def load(self, path: dict):
        self._model_dict = joblib.load(path)

        for model in self._model_dict.values():
            model.n_jobs = None

    def save(self, path):
        joblib.dump(self._model_dict, path)


def create_morgan_fingerprint_separate_backbone_models_with_random_forest_classifier(checkpoint_path) -> Tuple[
    object, object, ModelApiType, DatasetType]:
    model = MorganFingerprintSeparateBackboneModelsModel(model=RandomForestClassifier)
    model.load(checkpoint_path)
    return model, None, ModelApiType.skitlearn, DatasetType.fingerprint


def create_morgan_fingerprint_separate_backbone_models_with_xgboost_classifier(checkpoint_path) -> Tuple[
    object, object, ModelApiType, DatasetType]:
    model = MorganFingerprintSeparateBackboneModelsModel(model=xgb.XGBClassifier)
    model.load(checkpoint_path)
    return model, None, ModelApiType.skitlearn, DatasetType.fingerprint


def download_weights_for_morgan_fingerprint_separate_backbone_models(run, folder_path):
    weights_download_path = normpath(f'{folder_path}/best_model_checkpoint.pkl')
    print(f'{weights_download_path = }')
    if not os.path.exists(weights_download_path):
        with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
        ) as progress:
            progress.add_task(description="downloading model weights...", total=None)

            weights_file = run.file('best_model_checkpoint.pkl')
            weights_file.download(folder_path, replace=True)
    else:
        print('using weights from cache')
    return weights_download_path
