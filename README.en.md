[Deutsch](README.md) · **English**

# Brain tumor segmentation in MRI scans

I started this side project to see how closely a U-Net could trace the outline of a brain tumor in an MRI scan. I built and trained my own U-Net in PyTorch and compared it with a second U-Net that uses a ResNet-34 encoder pretrained on ImageNet.

[Open the Jupyter notebook](brain_tumor_segmentation.ipynb)

**Try the demo in your browser.** Download and unzip the project, then open [docs/mask-demo.html](docs/mask-demo.html). You can explore all three examples without Python, a GPU or the dataset.

## Why Dice and IoU?

In the example on the right, the prediction misses the entire target. It still gets **84.6% of the pixels** right because the background takes up so much space. Dice and IoU measure how much the two masks overlap. Both scores drop to zero here.

![Three synthetic masks showing a close match, an oversized prediction and a complete miss.](docs/masks.png)

I made the demo with geometric shapes. I left out the original scans because I couldn’t verify permission to publish them.

## How did the models perform?

I used 801 MRI scans from [Ahmed Hamada’s Br35H dataset](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection). I trained on 645 images and set aside 78 for validation and 78 for testing.

| Model | Dice | IoU |
| --- | ---: | ---: |
| Custom U-Net | 0.8799 | 0.8176 |
| U-Net with ResNet-34 | **0.8995** | **0.8380** |

I first evaluated 24 test images in the notebook. For this table, I averaged Dice and IoU over all 78 test images at a threshold of 0.5.

![Validation Dice peaked at 0.9163 in epoch 21 for my U-Net and 0.9229 in epoch 11 for the U-Net with ResNet-34.](docs/validation.svg)

[View the loss and Dice curves](reports/plots/unet_vs_smp.png)

## What I noticed during evaluation

My code skipped circular annotations. That left three training masks and one test mask empty. I rebuilt the missing test mask from the annotations and evaluated both models again without retraining them.

<details>
<summary>Train the models locally</summary>

I tested training on 64-bit Windows with Python 3.13.18, PyTorch 2.11 and an RTX 3080.

For these steps you’ll need [Conda](https://docs.conda.io/projects/conda/en/stable/commands/create.html), an NVIDIA GPU compatible with [PyTorch and CUDA 12.8](https://pytorch.org/get-started/previous-versions/) and a suitable driver. The training code won’t run as written on a Mac or a machine without CUDA.

The dataset is available separately. Check that you have permission to use it for your purpose. Place the `Br35H-Mask-RCNN` folder inside `brain_tumor_dataset/`.

Open an Anaconda Prompt in the project folder. The first line creates the environment. If you already set up `ComputerVision` for this project, just run the second line to activate it.

```shell
conda create -n ComputerVision python=3.13 pip
conda activate ComputerVision
python -m pip install -r requirements-gpu.txt
python -m ipykernel install --user --name computervision --display-name "ComputerVision (Python 3.13, CUDA)"
```

The last line registers the kernel with Jupyter. Open the notebook in [JupyterLab](https://jupyter.org/install) or [VS Code with the Jupyter extension](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) and select **ComputerVision (Python 3.13, CUDA)**. The imports cell prints the GPU name. Training stops if CUDA is unavailable.

</details>

The [MIT License](LICENSE) covers my code. The images belong to their respective rights holders.
