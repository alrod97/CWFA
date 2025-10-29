#!/usr/bin/env bash

CONFIG=$1
LOADFROM=$2
GPUS=$3
PORT=${PORT:-29506}


PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
CUDA_VISIBLE_DEVICES=2,3,4,6 python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py  $CONFIG --load-from $LOADFROM  --launcher pytorch  
