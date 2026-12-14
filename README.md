# Fashion-MNIST Classification with a CNN (PyTorch)

![Python](https://img.shields.io/badge/Python-3.x-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.8-ee4c2c) ![License](https://img.shields.io/badge/License-MIT-green)

A small convolutional neural network that recognises ten types of clothing in grayscale images from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). It reaches **88.8% accuracy** after 5 epochs, training on a CPU.

This was the final project of an IBM Skills Network deep-learning course (graded 100%).

## Approach

The images are resized from 28x28 to 16x16 pixels and fed to two convolution blocks:

| Layer | Details | Output shape |
|---|---|---|
| Input | grayscale image | 1 x 16 x 16 |
| Convolution block 1 | 5x5 convolution, batch norm, ReLU, 2x2 max pooling | 16 x 8 x 8 |
| Convolution block 2 | 5x5 convolution, batch norm, ReLU, 2x2 max pooling | 32 x 4 x 4 |
| Classifier | fully connected layer, batch norm | 10 |

Training uses cross-entropy loss and SGD with a learning rate of 0.1 and a batch size of 100.

**Data:** 60,000 training images and 10,000 test images, downloaded automatically by `torchvision`. The test images serve as the validation set.

**Classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

## Results

| Epoch | Cost (sum over batches) | Validation accuracy |
|---|---|---|
| 1 | 298.0 | 85.5% |
| 2 | 207.1 | 86.9% |
| 3 | 185.9 | 88.4% |
| 4 | 172.6 | 88.7% |
| 5 | 162.7 | 88.8% |

![Training cost and validation accuracy per epoch](images/training_curves.png)

Example inputs at 16x16 pixels:

![Three sample images with their classes](images/samples.png)

## Possible improvements

- Keep the original 28x28 resolution instead of downscaling.
- Shuffle the training data and add augmentation.
- Hold out a separate validation set, so the test images are only used once.
- Look at per-class accuracy to see which garments get confused.

## Run it

```bash
pip install -r requirements.txt
jupyter lab FashionMNISTProject-v1.ipynb   # notebook with saved outputs
# or
python fashion_mnist_cnn.py                # same model as a script
```

## Files

- `FashionMNISTProject-v1.ipynb`: executed course notebook with outputs
- `fashion_mnist_cnn.py`: standalone script with the same model and training settings
- `images/`: figures created by the script
- `requirements.txt`: dependencies

## License

My code is released under the MIT license, see [LICENSE](LICENSE). The notebook is based on a lab template © IBM Corporation, and the Fashion-MNIST dataset is published by Zalando Research.
