# Plant disease classifier

A convolutional neural network (CNN) that I built from scratch in PyTorch to recognise plant diseases from photos of leaves. It sorts each photo into one of 38 classes, such as *Tomato early blight*, *Apple scab* or *healthy*. No pretrained weights are used.

![Model prediction on an apple leaf with cedar rust](assets/applecedarrust.png)

## Results

- **98.72% validation accuracy** with the final model (experiment 4, 100 epochs).
- On the separate Kaggle test images, the final model got all 5 that I checked right. Four of them are shown in this README.

| Experiment | What changed | Validation accuracy |
|---|---|---|
| 1. Baseline | 20 epochs, batch size 16, learning rate 0.001 | – |
| 2. Lower learning rate | Learning rate 0.0001, 25 epochs | 98.3% |
| 3. Regularised | Weight decay and a learning rate scheduler, 30 epochs | – |
| 4. Longer training | Same as 3, for 100 epochs | **98.72%** |

All runs were tracked with Weights & Biases. The settings for each run are in `configs/`.

## How it works

```
leaf photo (224 x 224, RGB)
  -> 3 convolution blocks: 32, 64 and 128 filters, each with ReLU and max pooling
  -> fully connected layer with 512 units and 50% dropout
  -> 38 class scores
```

- **Data:** the [New Plant Diseases dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) from Kaggle, loaded with `ImageFolder` from its `train`, `valid` and `test` folders.
- **Preprocessing:** resized to 224 x 224, random horizontal flips for training, ImageNet colour normalisation.
- **Training:** Adam optimiser with weight decay (1e-4), cross-entropy loss, and `ReduceLROnPlateau`, which divides the learning rate by 10 when the validation loss stops improving for 3 epochs. A fixed seed makes runs repeatable.

## More predictions

| | |
|---|---|
| ![Tomato early blight](assets/tomotaearlyblight.png) | ![Apple scab](assets/applescab.png) |
| ![Healthy potato leaf](assets/tomota_health.png) | |

## Project structure

| Path | What it is |
|---|---|
| `src/dataset.py` | Data loading and preprocessing |
| `src/model.py` | The CNN |
| `src/train.py` | Training and validation loop, with W&B logging |
| `configs/` | Settings for each experiment |
| `scripts/` | Scripts that start a training run in the background |
| `notebooks/` | Predictions on test images |
| `duplicates.txt` | Images found in both the training and validation sets |

## Run it yourself

1. Install the packages: `pip install torch torchvision wandb pyyaml tqdm`
2. Download the dataset from Kaggle and put its `train`, `valid` and `test` folders inside `data/`.
3. Train, for example with the settings of experiment 4:
   ```bash
   python src/train.py --config configs/train_config_exp4.yaml
   ```
   The scripts in `scripts/` do the same in the background. They were written for a university GPU server, so change the conda path and GPU number for your machine.
4. Open `notebooks/evaluate_exp4.ipynb` to see predictions on test images.

## Limitations and next steps

- **The 98.72% is on the validation set.** This dataset was made by augmenting the original photos, and `duplicates.txt` lists images that appear in both training and validation. So the validation score is likely higher than the score on truly new photos.
- **The test folder is small** (33 images, without class folders), so it is only good for spot checks.
- **The photos are mostly single leaves on plain backgrounds.** Photos taken in a field will be harder.
- **Next steps:** make a split with no duplicates between training and validation, compare with a pretrained model such as ResNet or EfficientNet, and test on field photos.
