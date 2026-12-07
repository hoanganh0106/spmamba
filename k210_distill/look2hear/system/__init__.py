###
# Author: Kai Li
# Date: 2021-06-20 17:52:35
# LastEditors: Please set LastEditors
# LastEditTime: 2022-05-26 18:27:43
###


_LAZY = {
    'make_optimizer': '.optimizers',
    'AudioLightningModule': '.audio_litmodule',
    'DistillLightningModule': '.distill_litmodule',
    'load_teacher_model': '.distill_litmodule',
    'DPTNetScheduler': '.schedulers',
}


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(name)
    from importlib import import_module
    value = getattr(import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "make_optimizer",
    "AudioLightningModule",
    "DistillLightningModule",
    "load_teacher_model",
    "DPTNetScheduler",
]
