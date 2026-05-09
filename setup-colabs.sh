#!/bin/bash

sudo apt-get install python3.11
./setup.sh no
export PYTHONPATH=$PWD
pipenv install
