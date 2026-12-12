# CORE-DSE

**CORE-DSE: Coarse Extraction and Refinement with Time-Frequency Gated Cross-Attention for Directional Speech Extraction**

*Under review at ICASSP 2027.*

You can listen to audio samples on our [demo page](https://muefy.github.io/CORE-DSE-Audio-Demo/).

The official implementation will be released upon acceptance.

## Supplementary Results for Rebuttal

We present these results solely to elaborate on the preliminary experiments discussed in our response to Comment (2) from Reviewer #6EB7.

### Comparison of DOA Conditioning Strategies on Hard

We use SpatialNet as the FE, following Table 2 of the paper.
We also include DSENet [1] as a baseline and adjust its backbone configuration to match that of SpatialNet-CORE.

| Method | MACs (G/s) | Params (M) | PESQ ↑ | ESTOI (%) ↑ | SI-SDR (dB) ↑ |
|:---|---:|---:|---:|---:|---:|
| Concat | 25.35 | 1.74 | 2.72 | 81.00 | 11.67 |
| FiLM | 25.18 | 1.75 | 2.78 | 82.12 | 11.93 |
| Cross-attention | 27.52 | 1.84 | 2.83 | 82.59 | 12.14 |
| SoundCompass fusion [2] | 25.87 | 2.47 | 2.76 | 81.85 | 11.79 |
| DSENet [1] | 24.16 | 1.72 | 2.74 | 81.51 | 11.43 |
| **CORE (ours)** | 26.02 | 1.79 | **2.86** | **83.17** | **12.57** |

As shown in the table, the results on **Hard** are broadly consistent with those on **Easy** (Table 1 of the paper). CORE achieves the highest PESQ, ESTOI, and SI-SDR scores among all six methods.

## References

[1] K. Jing, W. Zhang, and Y. Gao, “End-to-End DOA-Guided Speech Extraction in Noisy Multi-Talker Scenarios,” in *Proc. Interspeech*, 2025, pp. 1443–1447. [Paper](https://www.isca-archive.org/interspeech_2025/jing25b_interspeech.html) | [GitHub](https://github.com/jingkangqi/DSENet)

[2] D. Choi and J.-W. Choi, “SoundCompass: Navigating Target Sound Extraction with Effective Directional Clue Integration in Complex Acoustic Scenes,” in *Proc. IEEE ICASSP*, 2026, pp. 15657–15661. [Paper](https://doi.org/10.1109/ICASSP55912.2026.11461583) | [GitHub](https://github.com/ChoiShio/SoundCompass)
