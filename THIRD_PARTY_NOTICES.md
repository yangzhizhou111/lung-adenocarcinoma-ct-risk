# Third-Party Notices

## Foundation Cancer Image Biomarker

The original training used `foundation-cancer-image-biomarker==1.0.0`.
The release constructs the same MONAI ResNet-50 trunk and identity head
directly, without installing FMCIB's unrelated application dependencies.
For training, set `FMCIB_WEIGHTS` to the original `model_weights.torch`
file below. Frozen inference already includes the fine-tuned parameters.

- [Official repository](https://github.com/AIM-Harvard/foundation-cancer-image-biomarker)
- [Upstream software license (MIT)](https://github.com/AIM-Harvard/foundation-cancer-image-biomarker/blob/master/LICENSE)
- Pretrained weights: Suraj Pai (2024), [Foundation Model for Cancer Imaging Biomarkers, v1](https://doi.org/10.5281/zenodo.10528450), Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), per the [DOI metadata](https://api.datacite.org/dois/10.5281/zenodo.10528450).
- Changes: we adapted the classification head and fine-tuned the last backbone stage for each task. The two FMCIB checkpoints include adapted parameters, not the original download. The software MIT license does not replace the upstream weights attribution.

Retain this notice with the code and FMCIB-derived model distribution.
Upstream license text, retrieved from the official repository:

```text
The MIT License (MIT)
Copyright (c) 2023 AIM-Harvard

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.
```

Other dependencies retain their respective licenses. This project's MIT
license does not grant rights to the clinical dataset; data access terms
are separate. The model is provided for research, not autonomous clinical use.
