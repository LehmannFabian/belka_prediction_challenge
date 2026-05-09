from lightning.pytorch.callbacks import EarlyStopping

class EarlyStoppingWithMinEpochs(EarlyStopping):

    def __init__(self, min_epochs, **kwargs):
        super().__init__(**kwargs)
        self._min_epochs = min_epochs

    def on_train_epoch_end(self, trainer,
                           pl_module):  # also needed because otherwise this will terminate training to early
        if trainer.current_epoch > self._min_epochs:
            super().on_train_epoch_end(trainer, pl_module)

    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch > self._min_epochs:
            super().on_validation_end(trainer, pl_module)
