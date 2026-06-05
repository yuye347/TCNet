

## tcNet

We propose a tcNet for cross-modality person ReID.

### Highlight

***

- `DCAL`: dual-criterion adaptive labeling for confidence-aware identity supervision.
- `GLPR`: global-local prototype refinement for intra-modality compactness.
- `CMM`: cross-modal calibration, including pairwise calibration and distribution-level calibration.

#### Results on two standard benchmarks

| Dataset        | mode            | R-1      | mAP      |
| -------------- | --------------- | -------- | -------- |
| SYSU-MM01 \[1] | All-Search      | \~ 78.8% | \~ 74.3% |
| SYSU-MM01      | Indoor-Search   | \~ 83.5% | \~ 86.1% |
| RegDB \[2]     | Visible-Thermal | \~ 93.0% | \~ 87.0% |
| RegDB          | Thermal-Visible | \~ 92.6% | \~ 86.7% |

\*The code has been tested in Python 3.7, Pytorch = 1.1.0.

#### 1. Datasets

- (1) SYSU-MM01 Dataset \[1] : The SYSU-MM01 dataset is a large-scale, challenging RGB-IR cross-modality Re-ID dataset collected from 6 cameras (4 RGB + 2 near-infrared) across indoor and outdoor environments, containing 287,628 RGB images, 15,792 IR images and 491 identities in total.
  - run `python pre_process_sysu.py`  after download the dataset, the trainning data will be stored in ".npy" format.
- (2) RegDB Dataset \[2] : The RegDB dataset contains 412 identities, where each identity has 10 RGB images and 10 IR images. This dataset is randomly divided, with half for training and the remainings for testing.

#### 2. Training

Train a model by

```python
python main.py --dataset sysu 
```

- `--dataset`: which dataset "sysu" or "regdb".

#### 3. Testing.

Test a model on SYSU-MM01 or RegDB dataset by

```python
python test.py --dataset sysu --mode all --gpu 0 --resume 'model_path'
```

- `--dataset`: which dataset "sysu" or "regdb".
- `--mode`: "all" or "indoor" all search or indoor search (only for sysu dataset)
- `--resume`: the saved model path.
- `--gpu`: which gpu to run.

#### 4. Citation

Most of the code of our backbone are borrowed from AGW \[3] and TSKD \[4].

Thanks a lot for the author's contribution.

Please cite the following paper in your publications if it is helpful:

<br />

#### 5. References

\[1] A. Wu, W\.-s. Zheng, H.-X. Yu, S. Gong, and J. Lai. Rgb-infrared crossmodality person re-identification. In IEEE International Conference on Computer Vision (ICCV), pages 5380–5389, 2017.

\[2] D. T. Nguyen, H. G. Hong, K. W. Kim, and K. R. Park. Person recognition system based on a combination of body images from visible light and thermal cameras. Sensors, 17(3):605, 2017.

\[3] Ye M, Shen J, Lin G, et al. Deep learning for person re-identification: A survey and outlook\[J]. IEEE transactions on pattern analysis and machine intelligence, 2021, 44(6): 2872-2893.

\[4]  Shi, J., Yin, X., Zhang, D., Zhang, Z., Xie, Y., Qu, Y.: Two-stage knowledge distillation for visible-infrared person re-identification. Pattern Recognition 169, 111850 (2026)
