# Third-party notices

## DM-Count

`crowdlib/losses.py` contains a port of the DM-Count loss (Sinkhorn solver, optimal-transport loss and loss
composition) from the official implementation:

* Repository: https://github.com/cvlab-stonybrook/DM-Count (commit cc5f2132e0d1328909f31b6d665b8e0b15c30467)
* Paper: Wang, B., H. Liu, D. Samaras, and M. Hoai Nguyen. 2020. "Distribution matching for crowd counting."
  NeurIPS 33.
* Licence: MIT License, Copyright (c) 2020 CVLab@StonyBrook

Original licence text:

```
MIT License

Copyright (c) 2020 CVLab@StonyBrook

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Pretrained weights

LiteDense and CSRNet load ImageNet weights from torchvision (`MobileNet_V3_Large_Weights.IMAGENET1K_V1` and
`VGG16_Weights.IMAGENET1K_V1`); the weights are downloaded by torchvision and are not included here.

## MobileCount

The MobileCount baseline was re-implemented from Wang et al. (2020), Neurocomputing 407: 292–299, and the authors'
public model definition (https://github.com/SelinaFelton/MobileCount). That repository carries no licence file, so no
code was copied.
