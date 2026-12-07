# QA Performance Measurements

Measured on CPU with one real IAM-line PNG (36,600 bytes). These are observations, not service-level objectives.

- Model initialization: 21.0 ms
- Direct single-image inference (preprocess + model + decode): 45.8 ms
- API POST /predict response time: 222.3 ms
- Peak Python tracemalloc during API call: 7.71 MB (not total process RSS)
- Model parameters: 228619
- Direct prediction text length: 0 characters
- API prediction text length: 0 characters
- Memory figure excludes native PyTorch/OpenCV allocations.
