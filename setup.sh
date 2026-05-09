#!/bin/bash

pip install pipenv-shebang
pip install pipenv
pip install dvc
pip install dvc-s3
pip install kaggle
pipenv install
pip install awscli

if [ "$1" == "" ];then
  aws configure
fi