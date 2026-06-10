# flake8: noqa
import os.path as osp
from basicsr.train import train_pipeline

import redeg.archs
import redeg.data
import redeg.models

if __name__ == '__main__':
    import os

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    train_pipeline(root_path)
