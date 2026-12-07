# LitTx relation classification with Qwen3 (decoder-only) and BioBart (encoder-decoder)

This project uses the dataset from the paper ["LitTx: A New Treatment Relation Extraction Dataset"](https://github.com/bionlproc/LitTx_dataset). The decoder-only model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), and the encoder-decoder model is [BioBART-v2-large](https://huggingface.co/GanjinZero/biobart-v2-large).

## 1. Set up on Cheaha with Singularity

To clone the repo from Cheaha and download the adapter weights for Qwen3 checkpoint, run the following:

```bash
git clone --branch final-project/decoder-only \
  https://github.com/xiaolingHuang22/RelationClassification_ClassProject.git
cd RelationClassification_ClassProject
git lfs pull
```

If `git lfs pull` returns `git: 'lfs' is not a git command`, run the following to create a small separate environment:

```bash
conda create -n littx-git-lfs -c conda-forge git-lfs
conda activate littx-git-lfs
```

Git version will need to be 2.0.0 or higher for Git LFS. To install, use this command:

```bash
conda install -n littx-git-lfs -c conda-forge "git>=2"
```

Download adapter weights and then exist the environment:

```bash
git lfs install --local
git lfs pull
ls -lh checkpoints/qwen3-focal-seed42/epoch-3/adapter_model.safetensors
conda deactivate
```

### One-time setup

After downloading the repo for the first time, to set up the environment on Cheaha, run the following only once:

```bash
export LITTX_CONTAINER_DIR="$HOME/littx-container"
mkdir -p "$LITTX_CONTAINER_DIR/hf-cache"

singularity pull "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" \
  docker://pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

singularity exec --cleanenv \
  --bind "$LITTX_CONTAINER_DIR:/littx-env,$PWD:/project" \
  --pwd /project "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" bash -ec '
    getconf GNU_LIBC_VERSION
    /usr/bin/gcc --version
    python -m venv --system-site-packages /littx-env/venv-devel
    /littx-env/venv-devel/bin/python -m pip install -r decoder_project/requirements.txt
    /littx-env/venv-devel/bin/python -m pip check
    cd dataset
    /littx-env/venv-devel/bin/python decrypt.py
  '
```

### Define littx_python

Inside the directory `RelationClassification_ClassProject`, when starting a new terminal, define `littx_python` as follows, which will be used to run training and evaluation for the models.

```bash
export LITTX_CONTAINER_DIR="$HOME/littx-container"

littx_python() {
  singularity exec --cleanenv --nv \
    --env "HF_HOME=/littx-env/hf-cache,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Run inside your Slurm GPU allocation},CC=/usr/bin/gcc" \
    --bind "$LITTX_CONTAINER_DIR:/littx-env,$PWD:/project" \
    --pwd /project "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" \
    /littx-env/venv-devel/bin/python "$@"
}

littx_python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

## 2. Fine-tuning the models with different loss functions

The file decoder_project/run.py contains the code for training and evaluating the models. The command decoder_project.run uses Qwen3 as its default model. Without `--model-id`, Qwen3 is the model selected. The command `decoder_project.run eval` performs evaluation on the split specified by `--split`, with `val` being the validation set and `test` the test set; `decoder_project.run train` fine-tunes the model. To change the path where output will be stored, modify `--output`. 

To select the BioBART model, pass the model name `GanjinZero/biobart-v2-large` to `--model-id`. Following is the shortcut for BioBART used in this project:

```bash
biobart_args=(
  --model-id GanjinZero/biobart-v2-large
  --revision bea4271e90b92356548f5e34eb694376c1db0cc3
  --precision full
)
```

The training output folder contains the following:
- `run.json`: training settings, resolved model revision when available, validation metrics for each epoch, the saved adapters from improving epochs.
- `best.json`: identifying the selected adapter. 
- `best-val-predictions.json`: contains predictions from the selected best epoch. 
- `loss.csv`: contains the mean training loss and ordinary validation cross-entropy.
- `loss.png`: training and validation loss plot.

The models are trained for a default of 4 epochs. To specify the number of training epochs, set `--epochs 20`. For example, the following trains Qwen3 with unweighted cross-entropy loss for 20 epochs:

```bash
littx_python -m decoder_project.run train --seed 42 --epochs 20 \
  --output-dir runs/qwen3-lora-20ep
```

Fine-tuning Qwen3 with LoRA and unweighted cross-entropy as the loss, setting seed to 42, trained for 4 epochs:

```bash
littx_python -m decoder_project.run train --seed 42 --output-dir runs/qwen3-lora
```

Fine-tuning Qwen3 with weighted (x2 on Conditional Treatment) cross-entropy as the loss:

```bash
littx_python -m decoder_project.run train --seed 42 --conditional-loss-weight 2 \
  --output-dir runs/qwen3-lora-conditional-weight2
```

Fine-tuning Qwen3 with label smooting as the loss; `b968826d9c46dd6066d109eabc6255188de91218` is the Hugging Face Git commit hash for Qwen/Qwen3-8B:

```bash
littx_python -m decoder_project.run train --seed 42 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --label-smoothing 0.1 --output-dir runs/qwen3-smooth-seed42
```

Fine-tuning Qwen3 with focal loss:

```bash
littx_python -m decoder_project.run train --seed 42 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --focal-gamma 1 --output-dir runs/qwen3-focal-seed42
```

Fine-tuning Qwen3 with balanced softmax:

```bash
littx_python -m decoder_project.run train --seed 42 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --balanced-softmax --output-dir runs/qwen3-balanced-seed42
```

Fine-tuning BioBART with cross-entropy:

```bash
littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --output-dir runs/biobart-v2-lora-seed42
```

Fine-tuning BioBART with weighted (x2 on Negative Treatment) cross-entropy:

```bash
littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --negative-loss-weight 2 --output-dir runs/biobart-v2-lora-seed42-weighted
```

## 3. Evaluating models on test set

Evaluate the frozen Qwen3-8B model on test set:

```bash
littx_python -m decoder_project.run eval --split test --output runs/qwen3-frozen-test.json
```

Evaluate the frozen BioBART model:

```bash
littx_python -m decoder_project.run eval --model-id GanjinZero/biobart-v2-large \
  --precision full --split test --output runs/biobart-v2-frozen-test.json
```

To evaluate a selected trained model on the test split, set `--run-dir` to the model output directory from training. Modify `--output` to the path that will store the output json file containing evaluation metrics. Following is an example to evaluate Qwen3 with unweighted cross-entropy:

```bash
littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora --split test \
  --output runs/qwen3-lora-test.json
```

## 4. Qwen3 focal loss checkpoint

This branch contains a packaged adapter of the fine-tuned Qwen3 model trained with focal loss. To directly use this checkpoint for evaluation, ran the following:

```bash
littx_python -m decoder_project.run eval \
  --run-dir checkpoints/qwen3-focal-seed42 \
  --split test --output runs/submission-focal-test.json
```
