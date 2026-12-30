# Dogs vs Cats Classifier (ResNet18 Transfer Learning)

A PyTorch image classifier that tells cats from dogs, using a ResNet18 pretrained on ImageNet.

## Results

| Metric | Value |
|---|---|
| Training accuracy (epoch 5) | 98.94% |
| Test accuracy | 98.76% |

## Approach

- Load pretrained ResNet18 and freeze its layers
- Replace the final layer with a 2-class linear layer (cats, dogs)
- Train only that layer for 5 epochs (Adam, lr 0.001, batch size 32, cross-entropy loss)
- Resize images to 224x224 and convert them to tensors

## Dataset

[salader/dogsvscats](https://www.kaggle.com/datasets/salader/dogsvscats) from Kaggle, downloaded in the notebook with `kagglehub`.

## Setup

```bash
git clone https://github.com/<your-username>/dogs-vs-cats-resnet18.git
cd dogs-vs-cats-resnet18
pip install -r requirements.txt
jupyter notebook dogs_vs_cats_resnet18.ipynb
```

A GPU is recommended. The notebook also runs on Google Colab.

## Output

The trained weights are saved as `resnet18_dogs_cats.pth`.

## Future Improvements

- Apply ImageNet normalization to the input images
- Add a validation split and data augmentation
- Fine-tune the last ResNet block
- Add a script to predict on a single image
