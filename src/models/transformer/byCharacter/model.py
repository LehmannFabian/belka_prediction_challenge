import os
from os.path import normpath
from typing import Literal

from datasets import Dataset
from torch import optim, nn

import lightning as L
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
from functools import cache
import torch

from src.datasets.general import DatasetType
from src.evaluation.evaluation import evaluate, get_single_scalar_metrics
from src.models.meta_data import ModelApiType
from src.models.transformer.byCharacter.tokenizer import CharacterBasedSmilesProteinBindingClassifierTokenizer

from rich.progress import Progress, SpinnerColumn, TextColumn

from src.models.transformer.collate_functions import get_collate_functions
from src.utils.utils import get_evaluation_dataframe_from_datapoints_where_some_targets_have_null_values

DATA_LOADER_ARGUMENTS = {
    "pin_memory": True,  # improves training time
    "num_workers": 3  # improves training time
}


class CharacterBasedSmilesProteinBindingClassifier(L.LightningModule):
    def __init__(
            self,
            token_embedding_size: int,
            maximum_sequence_length_appearing_in_training_proccess: int,
            tokenizer: CharacterBasedSmilesProteinBindingClassifierTokenizer,
            hidden_size_classifier,
            learning_rate,
            feed_forward_dimension_transformer_encoder,
            number_of_heads_transformer_encoder,
            classifier_dropout=0,
            num_warmup_steps=0,
            batch_size=32,
            for_batch_size_tuning=False,
            train_dataset: Dataset | None = None,
            val_dataset: Dataset | None = None,
            learning_rate_schedule: Literal['linear_decay_with_warmup', 'constant_with_warmup'] = 'linear_decay_with_warmup'
    ):

        super().__init__()
        self.save_hyperparameters({
            "hidden_size_classifier": hidden_size_classifier,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "feed_forward_dimension_transformer_encoder": feed_forward_dimension_transformer_encoder,
            "number_of_heads_transformer_encoder": number_of_heads_transformer_encoder,
            "num_warmup_steps": num_warmup_steps,
            "classifier_dropout": classifier_dropout,
            "token_embedding_size": token_embedding_size,
            "maximum_sequence_length_appearing_in_training_proccess": maximum_sequence_length_appearing_in_training_proccess,
            "learning_rate_schedule": learning_rate_schedule
        })

        self._learning_rate_schedule: Literal['linear_decay_with_warmup', 'constant_with_warmup'] = learning_rate_schedule

        self.num_warmup_steps = num_warmup_steps

        self._for_batch_size_tuning = for_batch_size_tuning
        self._token_embedding_size = token_embedding_size

        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._threshold = 0.5

        self._embeddingLayer = nn.Embedding(tokenizer.vocabulary_size, self._token_embedding_size)
        self._maximum_sequence_length_appearing_in_training_proccess = maximum_sequence_length_appearing_in_training_proccess

        self._train_dataset = train_dataset
        self._val_dataset = val_dataset

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self._token_embedding_size,
            nhead=number_of_heads_transformer_encoder,
            dim_feedforward=feed_forward_dimension_transformer_encoder,
            batch_first=True
        )
        self._transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

        self._classifier_dropout = nn.Dropout(p=classifier_dropout)

        self._linear1 = nn.Linear(self._token_embedding_size, hidden_size_classifier)
        self._relu = nn.ReLU()
        self._linear2 = nn.Linear(hidden_size_classifier, 3)
        self._sigmoid = nn.Sigmoid()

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

    def forward(self, x):
        padding_mask = x == 0
        embeddings = self._embeddingLayer(x)

        embeddings_with_positional_encoding = self._get_embeddings_with_positional_encoding(embeddings)
        output_transormer_encoder = self._transformer_encoder(embeddings_with_positional_encoding,
                                                              src_key_padding_mask=padding_mask)

        input_for_classifier = output_transormer_encoder[:, 0, :]
        input_for_classifier = self._classifier_dropout(input_for_classifier)

        output = self._linear1(input_for_classifier)
        output = self._relu(output)
        output = self._linear2(output)
        output = self._sigmoid(output)
        return output.squeeze(1)

    def _get_embeddings_with_positional_encoding(
            self,
            embeddings
    ): # adapted from position_encoding_solution from week7 nlp lecture HSLU - Andreas Marfurt - 2024

        pos_emb = torch.stack([
            self._absolute_position_encoding_cuda(i, self._token_embedding_size) for i in range(embeddings.shape[1])
        ], dim=0).to(
            embeddings)  # https://lightning.ai/docs/pytorch/latest/accelerators/accelerator_prepare.html#init-tensors-using-tensor-to-and-register-buffer
        pos_emb = pos_emb.unsqueeze(0)

        return embeddings + pos_emb

    @cache  # caches already made calls to speed up training
    def _absolute_position_encoding_cuda(self,
                                         position,
                                         dim): # copied from position_encoding_solution from week7 nlp lecture HSLU - Andreas Marfurt - 2024
        assert dim % 2 == 0, "Dimension must be even"
        # print(f'{self.device = }')
        pos_vector = torch.ones(dim).to(self.device) * position
        dim_vector = torch.arange(0, dim, 2).to(self.device)
        dim_vector = dim_vector / dim
        dim_vector = 10000 ** dim_vector
        pos_vector[0::2] = torch.sin(pos_vector[0::2] / dim_vector)
        pos_vector[1::2] = torch.cos(pos_vector[1::2] / dim_vector)
        pos_vector.requires_grad_(False)
        return pos_vector

    def training_step(self, batch, batch_idx):
        x = self._get_model_input_from_batch(batch)
        y = batch['model_target']

        y_hat = self(x)

        self._train_epoch_predictions.extend(y_hat.detach())
        self._train_epoch_targets.extend(y.detach())

        loss = self._loss_function(y_hat, y)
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
        y_hat = self(x)
        loss_target = batch['model_loss_target']

        self._validation_epoch_predictions.extend(y_hat)
        self._validation_epoch_targets.extend(batch['model_target'])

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
        optimizer = optim.Adam(self.parameters(), lr=self._learning_rate)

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


def create_character_based_smiles_model(checkpoint_path):
    tokenizer = CharacterBasedSmilesProteinBindingClassifierTokenizer.create_from_vocabulary(
        f'{checkpoint_path}/tokenizer_vocabulary.pkl'
    )
    print(tokenizer)

    files_in_checkpoint_folder = [f for f in os.listdir(checkpoint_path) if
                                  os.path.isfile(os.path.join(checkpoint_path, f)) if 'best-kaggle-score-epoch' in f]

    if len(files_in_checkpoint_folder) == 0:
        raise Exception(f'No model checkpoint found in directory {checkpoint_path}')

    model_checkpoint_path = f'{checkpoint_path}/{files_in_checkpoint_folder[0]}'

    model = CharacterBasedSmilesProteinBindingClassifier.load_from_checkpoint(
        model_checkpoint_path,
        maximum_sequence_length_appearing_in_training_proccess=None,
        tokenizer=tokenizer
    )

    return model, tokenizer, ModelApiType.torch, DatasetType.character_smiles


def download_weights_for_character_based_smiles_models(run, folder_path):
    weights_download_path = normpath(f'{folder_path}/model-weights')
    print(f'{weights_download_path = }')
    if not os.path.exists(weights_download_path):
        with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
        ) as progress:
            progress.add_task(description="downloading model weights...", total=None)

            tokenizer_weights_file = run.file('tokenizer_vocabulary.pkl')

            model_weights_file = [f for f in run.files() if
                                  'best-kaggle-score-epoch' in f.name][0]
            model_weights_file.name = model_weights_file.name.replace('checkpoints/', '')

            tokenizer_weights_file.download(f'{weights_download_path}', replace=True)
            model_weights_file.download(f'{weights_download_path}', replace=True)
    else:
        print('using weights from cache')
    return weights_download_path
