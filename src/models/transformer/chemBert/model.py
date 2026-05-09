import os
from enum import Enum
from os.path import normpath
from typing import Literal

import pandas as pd
import torch
from datasets import Dataset
from rich.progress import Progress, SpinnerColumn, TextColumn
from torch import optim, nn

import lightning as L
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
from transformers import RobertaTokenizer, RobertaModel

from src.datasets.general import ProteinName, DatasetType
from src.evaluation.evaluation import evaluate, get_single_scalar_metrics
from src.models.meta_data import ModelApiType
from src.models.transformer.collate_functions import get_collate_functions
from src.utils.utils import get_evaluation_dataframe_from_datapoints_where_some_targets_have_null_values

DATA_LOADER_ARGUMENTS = {
    "pin_memory": True,  # improves training time
    "num_workers": 3  # improves training time
}


class PretrainedModel(Enum):
    ChemBERTa_5M_MLM = "DeepChem/ChemBERTa-5M-MLM"
    ChemBERTa_10M_MLM = "DeepChem/ChemBERTa-10M-MLM"
    ChemBERTa_77M_MLM = "DeepChem/ChemBERTa-77M-MLM"
    ChemBERTa_5M_MTR = "DeepChem/ChemBERTa-5M-MTR"
    ChemBERTa_10M_MTR = "DeepChem/ChemBERTa-10M-MTR"
    ChemBERTa_77M_MTR = "DeepChem/ChemBERTa-77M-MTR"


PRETRAINED_MODEL_REVISION_DICT: dict[str, str] = {
    PretrainedModel.ChemBERTa_5M_MLM.value: "695672a601a8077ace5d0a6fc2529e93cc9cfa9c",
    PretrainedModel.ChemBERTa_10M_MLM.value: "a5cfe173103cff3149e7322130342a4880010cba",
    PretrainedModel.ChemBERTa_77M_MLM.value: "ed8a5374f2024ec8da53760af91a33fb8f6a15ff",
    PretrainedModel.ChemBERTa_5M_MTR.value: "a642f2611383af9c37550b805ca0ecc279079914",
    PretrainedModel.ChemBERTa_10M_MTR.value: "b65d0a6af3156071d9519e867d695aa265bb393f",
    PretrainedModel.ChemBERTa_77M_MTR.value: "66b895cab8adebea0cb59a8effa66b2020f204ca"
}


class ChemBertClassifier(L.LightningModule):
    def __init__(
            self,
            pretrained_model: str,
            maximum_sequence_length_appearing_in_training_proccess: int,
            hidden_size_classifier,
            learning_rate_pretrained_model,
            learning_rate_classifier,
            classifier_dropout=0,
            num_warmup_steps=0,
            batch_size=32,
            for_batch_size_tuning=False,
            train_dataset: Dataset | None = None,
            val_dataset: Dataset | None = None,
            pretrained_model_revision: str | None = None,
            positive_class_weights: list[int, int, int] = None,
            nan_target_variables_in_training_set: bool = False,
            learning_rate_schedule: Literal['linear_decay_with_warmup', 'constant_with_warmup'] = 'linear_decay_with_warmup',
            uses_weighted_loss=False # bugfix for loading from checkpoint
    ):
        super().__init__()
    
        if pretrained_model_revision is None:
            print('!!!!! Warning !!!!')
            print(
                f'No revision for the pretrained model "{pretrained_model}" was passed. To ensure full reproducibility, you should pass a revision with the argument "pretrained_model_revision"')
            pretrained_model_revision: str = PRETRAINED_MODEL_REVISION_DICT[pretrained_model]
            print(f'Proceeding with revision number {pretrained_model_revision}')
            print('!' * 50)

        self._uses_weighted_loss = (positive_class_weights is not None) or uses_weighted_loss
        self._positive_class_weights = positive_class_weights
        self._nan_target_variables_in_training_set = nan_target_variables_in_training_set

        self.save_hyperparameters({
            "hidden_size_classifier": hidden_size_classifier,
            "learning_rate_pretrained_model": learning_rate_pretrained_model,
            "learning_rate_classifier": learning_rate_classifier,
            "batch_size": batch_size,
            "num_warmup_steps": num_warmup_steps,
            "classifier_dropout": classifier_dropout,
            "pretrained_model": pretrained_model,
            "pretrained_model_revision": pretrained_model_revision,
            "maximum_sequence_length_appearing_in_training_proccess": maximum_sequence_length_appearing_in_training_proccess,
            "uses_weighted_loss": self._uses_weighted_loss,
            "positive_class_weights": self._positive_class_weights,
            "nan_target_variables_in_training_set": self._nan_target_variables_in_training_set,
            "learning_rate_schedule": learning_rate_schedule
        })

        self._learning_rate_schedule: Literal['linear_decay_with_warmup', 'constant_with_warmup'] = learning_rate_schedule

        self.num_warmup_steps = num_warmup_steps

        self._for_batch_size_tuning = for_batch_size_tuning

        self._batch_size = batch_size
        self._learning_rate_pretrained_model = learning_rate_pretrained_model
        self._learning_rate_classifier = learning_rate_classifier
        self._threshold = 0.5

        self._pretrained_model = RobertaModel.from_pretrained(pretrained_model, revision=pretrained_model_revision)
        self._pretrained_model.train()

        self._maximum_sequence_length_appearing_in_training_proccess = maximum_sequence_length_appearing_in_training_proccess

        self._train_dataset = train_dataset
        self._val_dataset = val_dataset

        self._classifier_dropout = nn.Dropout(p=classifier_dropout)

        self._linear1 = nn.Linear(self._pretrained_model.config.hidden_size, hidden_size_classifier)
        self._bn1 = nn.BatchNorm1d(hidden_size_classifier)
        self._relu = nn.ReLU()
        self._linear2 = nn.Linear(hidden_size_classifier, 3)
        self._sigmoid = nn.Sigmoid()

        nn.init.xavier_uniform_(self._linear1.weight)
        nn.init.xavier_uniform_(self._linear2.weight)

        self._sigmoid = nn.Sigmoid()

        if self._uses_weighted_loss:
            if positive_class_weights is None: 
                # only accours when when loading model from checkpoint (quick bugfix)
                # happens, when positive class weights were not stored properly
                print('!'*10)
                print('set positive class weights for all classes to 1, because no weights were provided')
                print('!'*10)
                self._positive_class_weights = torch.tensor([1, 1, 1])
                self._loss_function = nn.BCEWithLogitsLoss(pos_weight=self._positive_class_weights)
            else:
                self._positive_class_weights = torch.tensor(positive_class_weights)
                self._loss_function = nn.BCEWithLogitsLoss(pos_weight=self._positive_class_weights)
        else:
            self._loss_function = nn.BCELoss()

        self._epoch_train_losses = []
        self._train_epoch_targets = []
        self._train_epoch_predictions = []

        self._epoch_validation_losses = []
        self._validation_epoch_targets = []
        self._validation_epoch_predictions = []

        self._best_validation_epoch_kaggle_score = None
        self._best_validation_epoch_prediction_df = None

    @property
    def best_validation_epoch_kaggle_score(self):
        if self._best_validation_epoch_kaggle_score is None:
            raise Exception('No validation epoch was executed on this model yet!')
        return self._best_validation_epoch_kaggle_score

    def set_validation_set(self, dataset):
        self._val_dataset = dataset

    def train_dataloader(self):
        collate_fn, collate_fn_for_batchsize_tuning = get_collate_functions(
            self._maximum_sequence_length_appearing_in_training_proccess
        )

        if self._for_batch_size_tuning:
            print(
                'padd to max sequence length !!!')  # inform that pad to maxlength <- should prevent unintenionally using this setting
            collate_fn_to_use = collate_fn_for_batchsize_tuning
        else:
            collate_fn_to_use = collate_fn

        if self._train_dataset is None:
            raise Exception(f'No training dataset was defined!')

        return DataLoader(self._train_dataset, batch_size=self._batch_size | self.hparams.batch_size,
                          **DATA_LOADER_ARGUMENTS, shuffle=True, collate_fn=collate_fn_to_use)

    def val_dataloader(self):
        collate_fn, collate_fn_for_batchsize_tuning = get_collate_functions(
            self._maximum_sequence_length_appearing_in_training_proccess
        )

        if self._val_dataset is None:
            raise Exception(f'No validation dataset was defined!')

        return DataLoader(self._val_dataset, batch_size=self._batch_size | self.hparams.batch_size,
                          **DATA_LOADER_ARGUMENTS, collate_fn=collate_fn)

    def get_class_predictions_from_model_outputs(self, model_output):
        return (model_output > self._threshold).to(float)

    def log_best_epoch_validation_accuracy_model_to_wandb(
            self):
        if self._best_validation_epoch_prediction_df is None:
            raise Exception("No metrics for wandb were generated yet!")

        evaluate(self._best_validation_epoch_prediction_df, wandb_run_subfolder_path='validation', log_to_wandb=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        binds_probabilities, logits = self(batch)

        return binds_probabilities

    def forward(self, x):
        """
            Predicts for an input sequence representing a molecule, given by the model's tokenizer,
            the protein binding affinity for the proteins brd4, hsa, and seh.

            Parameters:
            -------------
            x: input sequence

            -------------
            Returns:
                tuple:
                    0: 1d tensor, representing the probability, that the molecule binds to brd4, hsa and seh (in that order)
                    0: 1d tensor, representing the output logits, for the three proteins brd4, hsa and seh (in that order)
        """

        padding_token_id = 0
        padding_mask = x != padding_token_id

        output_transfomer = self._pretrained_model(input_ids=x, attention_mask=padding_mask)
        input_for_classifier = output_transfomer.pooler_output
        input_for_classifier = self._classifier_dropout(input_for_classifier)
        output = self._linear1(input_for_classifier)
        output = self._bn1(output)
        output = self._relu(output)
        output_logits = self._linear2(output)
        output = self._sigmoid(output_logits)

        return output.squeeze(1), output_logits

    def _get_loss(self, y, y_hat, y_hat_logits):

        if self._nan_target_variables_in_training_set:
            brd4_target = y[:, 0]
            hsa_target = y[:, 1]
            seh_target = y[:, 2]

            brd4_idxs = torch.nonzero(~torch.isnan(brd4_target), as_tuple=True)[0]
            hsa_idxs = torch.nonzero(~torch.isnan(hsa_target), as_tuple=True)[0]
            seh_idxs = torch.nonzero(~torch.isnan(seh_target), as_tuple=True)[0]

            loss_brd4 = self._loss_function(y_hat[brd4_idxs, 0], brd4_target[brd4_idxs])
            loss_hsa = self._loss_function(y_hat[hsa_idxs, 1], hsa_target[hsa_idxs])
            loss_seh = self._loss_function(y_hat[seh_idxs, 2], seh_target[seh_idxs])

            return loss_brd4 + loss_hsa + loss_seh

        if self._uses_weighted_loss:
            return self._loss_function(y_hat_logits, y)

        return self._loss_function(y_hat, y)

    def training_step(self, batch, batch_idx):
        x = self._get_model_input_from_batch(batch)
        y = batch['model_target']

        y_hat, y_hat_logits = self(x)

        self._train_epoch_predictions.extend(y_hat.detach())
        self._train_epoch_targets.extend(y.detach())

        loss = self._get_loss(y=y, y_hat=y_hat, y_hat_logits=y_hat_logits)

        self.log("train_loss", loss, prog_bar=True)
        self._epoch_train_losses.append(float(loss.cpu()))

        return loss

    def _get_model_input_from_batch(self, batch):
        return batch['model_input']

    def on_train_epoch_end(self):
        epoch_prediction_df = get_evaluation_dataframe_from_datapoints_where_some_targets_have_null_values(
            predictions=torch.stack(self._train_epoch_predictions),
            targets=torch.stack(self._train_epoch_targets),
            model=self
        )

        scalar_metrics_all = get_single_scalar_metrics(epoch_prediction_df, dict_key_prefix='epoch_train_')
        self.log_dict(scalar_metrics_all)

        if len(self._epoch_train_losses) > 0:
            epoch_loss = sum(self._epoch_train_losses) / len(self._epoch_train_losses)
            self.log('epoch_train_loss', epoch_loss)

        self._epoch_train_losses.clear()
        self._train_epoch_targets.clear()
        self._train_epoch_predictions.clear()

    def validation_step(self, batch, batch_idx):
        x = self._get_model_input_from_batch(batch)
        y_hat, y_hat_logits = self(x)
        loss_target = batch['model_loss_target']

        self._validation_epoch_predictions.extend(y_hat)
        self._validation_epoch_targets.extend(batch['model_target'])

        if self._uses_weighted_loss:
            loss = self._loss_function(y_hat_logits, loss_target)
        else:
            loss = self._loss_function(y_hat, loss_target)

        self.log("val_loss", loss)
        self._epoch_validation_losses.append(float(loss.cpu()))

        return loss

    def on_validation_epoch_end(self):

        epoch_prediction_df = get_evaluation_dataframe_from_datapoints_where_some_targets_have_null_values(
            predictions=torch.stack(self._validation_epoch_predictions),
            targets=torch.stack(self._validation_epoch_targets),
            model=self
        )

        scalar_metrics_all = get_single_scalar_metrics(epoch_prediction_df, dict_key_prefix='epoch_val_')

        kaggle_score = scalar_metrics_all['epoch_val_kaggle_score']
        self.log_dict(scalar_metrics_all)

        if (self._best_validation_epoch_kaggle_score is None) or (
                kaggle_score > self._best_validation_epoch_kaggle_score):
            self._best_validation_epoch_kaggle_score = kaggle_score
            self._best_validation_epoch_prediction_df = epoch_prediction_df

        if len(self._epoch_validation_losses) > 0:
            epoch_loss = sum(self._epoch_validation_losses) / len(self._epoch_validation_losses)
            self.log('epoch_val_loss', epoch_loss)

        self._epoch_validation_losses.clear()
        self._validation_epoch_predictions.clear()
        self._validation_epoch_targets.clear()

    def configure_optimizers(self):
        params_without_pretrained_model = [p for n, p in self.named_parameters() if "pretrained_model" not in n]

        optimizer_grouped_parameters = [
            {
                "params": self._pretrained_model.parameters(),
                "lr": self._learning_rate_pretrained_model
            },
            {
                "params": params_without_pretrained_model,
                "lr": self._learning_rate_classifier
            }
        ]

        optimizer = optim.Adam(optimizer_grouped_parameters)

        if self._learning_rate_schedule == 'linear_decay_with_warmup':
            scheduler_obj = get_linear_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=self.num_warmup_steps,
                num_training_steps=self.trainer.estimated_stepping_batches
            )
        elif self._learning_rate_schedule == 'constant_with_warmup':
            scheduler_obj = get_constant_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=self.num_warmup_steps
            )
        else:
            raise Exception('configured scheduler not supported')

        scheduler = {
            'scheduler': scheduler_obj,
            'interval': 'step',
            'frequency': 1
        }

        return [optimizer], scheduler


def create_chem_based_smiles_model(checkpoint_path):
    files_in_checkpoint_folder = [f for f in os.listdir(checkpoint_path) if
                                  os.path.isfile(os.path.join(checkpoint_path, f)) if 'best-kaggle-score-epoch' in f]

    if len(files_in_checkpoint_folder) == 0:
        raise Exception(f'No model checkpoint found in directory {checkpoint_path}')

    model_checkpoint_path = f'{checkpoint_path}/{files_in_checkpoint_folder[0]}'

    model = ChemBertClassifier.load_from_checkpoint(
        model_checkpoint_path,
        maximum_sequence_length_appearing_in_training_proccess=None
    )

    tokenizer = RobertaTokenizer.from_pretrained(
        model._pretrained_model.config._name_or_path,
        revision=model.hparams.pretrained_model_revision
    )

    return model, tokenizer, ModelApiType.torch, DatasetType.character_smiles


def download_weights_for_chem_bert_model(run, folder_path):
    weights_download_path = normpath(f'{folder_path}/model-weights')
    print(f'{weights_download_path = }')
    if not os.path.exists(weights_download_path):
        with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
        ) as progress:
            progress.add_task(description="downloading model weights...", total=None)

            model_weights_file = [f for f in run.files() if
                                  'best-kaggle-score-epoch' in f.name][0]
            model_weights_file.name = model_weights_file.name.replace('checkpoints/', '')

            model_weights_file.download(f'{weights_download_path}', replace=True)
    else:
        print('using weights from cache')
    return weights_download_path
