from enum import Enum


class LearningRateSchedules(Enum):
    linear_decay_with_warmup="linear_decay_with_warmup"
    constant_with_warmup = "constant_with_warmup"
