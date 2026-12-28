|  | onnx | pytorch |
| --- | --- | --- |
| Image size | 1,034 MB | 2,041 MB |
| Compressed (gzip) | 763 MB | 1,039 MB |
| of which libraries (site-packages) | 209 MB | 1,216 MB |
| of which model files | 705 MB | 705 MB |
| Models loaded, no network | student, teacher | student, teacher |
| Load time, no network | 1.1 s | 5.0 s |
| Container start to /health | 1.6 s | 5.7 s |
| Memory after probes | 624 MB | 1047 MB |
| Memory peak | 629 MB | 1053 MB |
| Largest packages | onnxruntime 80 MB<br>numpy 41 MB<br>numpy.libs 28 MB<br>hf_xet 12 MB<br>tokenizers 12 MB | torch 862 MB<br>transformers 107 MB<br>sympy 69 MB<br>numpy 41 MB<br>numpy.libs 28 MB |

| Model | Probes | Same label | Max prob diff |
| --- | --- | --- | --- |
| student | 12 | 12 | 3.0e-07 |
| teacher | 12 | 12 | 6.6e-07 |

All labels agree.
