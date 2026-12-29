# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# Rohan Singh's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/tensorix.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Implement AdaDelta Update Step](https://www.tensortonic.com/problems/adadelta-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized AdaDelta update in NumPy using running gradient and parameter-update averages without a manual learning rate. |
| [AdaGrad Optimizer](https://www.tensortonic.com/problems/adagrad-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized AdaGrad update in NumPy with accumulated squared gradients and adaptive per-parameter learning rates. |
| [Implement Adam Optimizer Step](https://www.tensortonic.com/problems/adam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vectorized Adam optimizer step in NumPy with first and second moments, bias correction, and elementwise parameter updates. |
| [Find a Go Group and Its Liberties](https://www.tensortonic.com/problems/alphago-l01-group-liberties?utm_source=github&utm_medium=community&utm_campaign=solutions) | Trace the orthogonally connected stones containing one occupied board point and collect every distinct empty intersection adjacent to that group. |
| [Initialize Legal MCTS Edge Statistics](https://www.tensortonic.com/problems/alphago-l03-initialize-edge-statistics?utm_source=github&utm_medium=community&utm_campaign=solutions) | A newly expanded search node receives one edge for every action, but only legal actions receive prior mass. |
| [Anchor Box Generation](https://www.tensortonic.com/problems/anchor-box-generation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate object-detection anchor boxes across a feature grid for every scale and aspect-ratio combination. |
| [Estimate a Scalar Derivative](https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate a scalar polynomial derivative with a forward finite difference using coefficients ordered by ascending power. |
| [Check a Product-Chain Gradient](https://www.tensortonic.com/problems/autograd-l01-gradient-check-product-chain?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compare analytic gradients with forward-difference estimates for a two-operation scalar graph. |
| [Measure Scalar Expression Partials](https://www.tensortonic.com/problems/autograd-l01-scalar-expression-partials?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate the three partial derivatives of a scalar expression by perturbing one input at a time. |
| [Apply Local Vector-Jacobian Rules](https://www.tensortonic.com/problems/autograd-l05-local-vjp-rules?utm_source=github&utm_medium=community&utm_campaign=solutions) | A reverse-mode autodiff engine moves an upstream scalar gradient through one operation at a time. |
| [Accumulate Shared-Path Gradients](https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Accumulate Shared-Path Gradients, and return one accumulated gradient for every reachable leaf ID. |
| [Bootstrap Mean & Confidence Interval](https://www.tensortonic.com/problems/bootstrap-mean?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate a sample mean and confidence interval through reproducible bootstrap resampling of numeric observations. |
| [Implement Contrastive Loss (Siamese)](https://www.tensortonic.com/problems/contrastive-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Siamese-network contrastive loss using pair labels, embedding distances, and a separation margin. |
| [Cosine Embedding Loss](https://www.tensortonic.com/problems/cosine-embedding-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute cosine embedding loss for similar and dissimilar vector pairs using labels and a configurable margin. |
| [Implement Cosine Similarity](https://www.tensortonic.com/problems/cosine-similarity?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement cosine similarity from scratch with NumPy. Covers dot products, Euclidean norms and zero-vector handling, with tests in the browser. |
| [Named-Dimension Batched Attention Scores](https://www.tensortonic.com/problems/cs336-l02-einsum-attention-scores?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute batched multi-head query-key scores by contracting only the head-width dimension. |
| [Decode Attention with a KV Cache](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Append one key and value position to a KV cache and compute grouped-query attention for the next token. |
| [Patchify a Batch of Images](https://www.tensortonic.com/problems/cs336-l17-vision-transformer-patchify?utm_source=github&utm_medium=community&utm_campaign=solutions) | Split PyTorch image batches into a row-major grid of non-overlapping flattened Vision Transformer patches. |
| [Implement Dot Product](https://www.tensortonic.com/problems/dot-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the dot product of equal-length numeric vectors by summing element-wise products without library shortcuts. |
| [Implement Dropout (Training Mode)](https://www.tensortonic.com/problems/dropout-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement training-mode dropout in NumPy with random masking and inverted scaling of retained activations. |
| [ELU Activation](https://www.tensortonic.com/problems/elu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ELU activation element-wise, retaining positive inputs and exponentially transforming negative values. |
| [Compute Entropy for a Node](https://www.tensortonic.com/problems/entropy-node?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute decision-tree node entropy from class labels using empirical class probabilities and base-two logarithms. |
| [Expected Value (Discrete Distribution)](https://www.tensortonic.com/problems/expected-value-discrete?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the expected value of a discrete distribution from matched outcomes and normalized probabilities. |
| [Implement Gradient Descent for a 1D Quadratic](https://www.tensortonic.com/problems/gradient-descent-quadratic?utm_source=github&utm_medium=community&utm_campaign=solutions) | Optimize a one-dimensional quadratic with iterative gradient descent and return the parameter trajectory. |
| [Implement Hinge Loss (Binary SVM)](https://www.tensortonic.com/problems/hinge-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute binary SVM hinge loss from signed labels and prediction scores using the required margin. |
| [Implement Huber Loss](https://www.tensortonic.com/problems/huber-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Huber loss with quadratic errors near zero and linear penalties beyond a configurable threshold. |
| [Label Smoothing Loss](https://www.tensortonic.com/problems/label-smoothing-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute multiclass cross-entropy with label smoothing by distributing target mass across all classes. |
| [Implement Leaky ReLU (with α)](https://www.tensortonic.com/problems/leaky-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply Leaky ReLU element-wise with a configurable negative slope while retaining positive inputs. |
| [Learning Rate Scheduler (Linear Decay)](https://www.tensortonic.com/problems/linear-lr-scheduler?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a linearly decaying learning rate across training steps between configured start and end values. |
| [Logistic Regression Training Loop](https://www.tensortonic.com/problems/logistic-regression-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train binary logistic regression in NumPy using sigmoid probabilities, gradient descent, and learned weight and bias parameters. |
| [Matrix Transpose](https://www.tensortonic.com/problems/matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in NumPy without built-in transpose helpers, preserving rectangular shapes and the original input. |
| [Max Pooling Forward](https://www.tensortonic.com/problems/maxpool-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply 2D max pooling to a numeric matrix using a configurable square window and stride. |
| [Mean, Median, Mode](https://www.tensortonic.com/problems/mean-median-mode?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate the mean, median, and deterministic mode of a numeric collection, including tied frequencies. |
| [Mean Squared Error (MSE)](https://www.tensortonic.com/problems/mean-squared-error?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute mean squared error between predictions and targets by averaging their squared element-wise differences. |
| [Pad Sequences](https://www.tensortonic.com/problems/pad-sequences?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pad or truncate variable-length token ID sequences in NumPy with configurable maximum length and padding values. |
| [Percentiles / Quantiles](https://www.tensortonic.com/problems/percentiles?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate requested percentiles from numeric data using the interpolation rule specified by the problem. |
| [Polynomial Features](https://www.tensortonic.com/problems/polynomial-features?utm_source=github&utm_medium=community&utm_campaign=solutions) | Expand numeric inputs into polynomial features through a specified degree using deterministic column ordering. |
| [Implement Positional Encoding (sin/cos)](https://www.tensortonic.com/problems/positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate sinusoidal Transformer positional encodings across sequence positions and embedding dimensions, with the formula and tests in the browser. |
| [Precision and Recall at K](https://www.tensortonic.com/problems/precision-recall-at-k?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute precision@K and recall@K for recommendation systems by comparing ranked predictions with relevant items, with tests in the browser. |
| [Prioritized Experience Replay](https://www.tensortonic.com/problems/priority-replay-sample?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute prioritized replay sampling probabilities and normalized importance weights from transition priorities. |
| [Implement R² Score (Coefficient of Determination)](https://www.tensortonic.com/problems/r2-score?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the coefficient of determination from targets and predictions with explicit constant-target handling. |
| [Implement ReLU Activation](https://www.tensortonic.com/problems/relu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ReLU activation element-wise by replacing negative values with zero and preserving nonnegative inputs. |
| [Remove Stopwords](https://www.tensortonic.com/problems/remove-stopwords?utm_source=github&utm_medium=community&utm_campaign=solutions) | Remove tokens found in a supplied stopword collection while preserving the order of remaining words. |
| [RMSProp Optimizer (Single Update Step)](https://www.tensortonic.com/problems/rmsprop-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one RMSProp update in NumPy using an exponential squared-gradient average and adaptive scaling. |
| [RNN Step Forward (Tanh Cell)](https://www.tensortonic.com/problems/rnn-step-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vanilla RNN timestep with affine input and recurrent transforms followed by tanh activation. |
| [Sample Variance & Standard Deviation](https://www.tensortonic.com/problems/sample-var-std?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute sample variance and standard deviation with Bessel's correction from a numeric collection. |
| [SELU Activation](https://www.tensortonic.com/problems/selu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply SELU activation element-wise with scaled positive values and exponential negative values. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [Implement Swish Activation](https://www.tensortonic.com/problems/swish-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the Swish activation element-wise in NumPy by multiplying each input by its sigmoid, computed without overflow. |
| [Text Chunking](https://www.tensortonic.com/problems/text-chunking?utm_source=github&utm_medium=community&utm_campaign=solutions) | Split text into ordered chunks under the requested size and overlap rules without dropping content. |
| [Implement z-Score Standardization](https://www.tensortonic.com/problems/zscore-standardization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Standardize NumPy features to zero mean and unit variance with explicit handling for constant columns. |
| [Allocate KV Cache Blocks](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-block-allocator?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Attend with a KV Cache](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-kv-cache-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Size the KV Cache](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-kv-cache-capacity?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Measure TTFT, TPOT and Throughput](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-latency-metrics?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Plan One Continuous Batching Step](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-plan-batch-step?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Build Grounded Context](https://www.tensortonic.com/projects/rag-agent/rag-build-context?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Validate Citations Against Retrieved Evidence](https://www.tensortonic.com/projects/rag-agent/rag-cited-answer?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Create Searchable Chunk Embeddings](https://www.tensortonic.com/projects/rag-agent/rag-create-text-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Split Documents into Retrieval Chunks](https://www.tensortonic.com/projects/rag-agent/rag-load-documents?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Evaluate Whether Retrieval Found the Expected Evidence](https://www.tensortonic.com/projects/rag-agent/rag-recall-at-k?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Retrieve the Most Relevant Chunks](https://www.tensortonic.com/projects/rag-agent/rag-retrieve-top-k?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Compute the Learning Target](https://www.tensortonic.com/projects/rl-environment/rl-env-learning-target?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Move an Agent on a Grid](https://www.tensortonic.com/projects/rl-environment/rl-env-move-agent?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Score a Path with a Safe Progress Bonus](https://www.tensortonic.com/projects/rl-environment/rl-env-progress-bonus?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Decide the Reward and Whether the Episode Ended](https://www.tensortonic.com/projects/rl-environment/rl-env-step-outcome?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Frame Energy in Decibels](https://www.tensortonic.com/projects/voice-activity-detection/vad-frame-energy?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Segment Embeddings](https://www.tensortonic.com/research/bert/bert-segment-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build BERT input embeddings by summing learned token, position, and sentence-segment embedding vectors. |
| [GAN Training Loop](https://www.tensortonic.com/research/gan/gan-training-loop?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one GAN training iteration with separate discriminator and generator forward and update steps. |
| [BatchNorm in ResNet](https://www.tensortonic.com/research/resnet/resnet-batch-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ResNet batch normalization with channel statistics, learned scale and bias, and training or inference behavior. |
| [Bottleneck Block](https://www.tensortonic.com/research/resnet/resnet-bottleneck?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a ResNet bottleneck block using 1x1 channel reduction, 3x3 convolution, and 1x1 channel expansion. |
| [Scaled Dot-Product Attention](https://www.tensortonic.com/research/transformer/transformers-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement scaled dot-product attention in PyTorch using query-key scores, softmax weights, and value aggregation. |
| [Embedding Layer](https://www.tensortonic.com/research/transformer/transformers-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create PyTorch token embeddings and scale each lookup by the square root of the Transformer model dimension. |
| [Encoder Block](https://www.tensortonic.com/research/transformer/transformers-encoder-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a Transformer encoder block with multi-head attention, residual paths, layer normalization, and a feed-forward network. |
| [Feed-Forward Network](https://www.tensortonic.com/research/transformer/transformers-feed-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the Transformer's position-wise feed-forward network with two linear projections and a ReLU activation. |
| [Layer Normalization](https://www.tensortonic.com/research/transformer/transformers-layer-normalization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Transformer layer normalization in PyTorch using per-token mean, variance, scale, and bias. |
| [Multi-Head Attention](https://www.tensortonic.com/research/transformer/transformers-multi-head-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build multi-head attention in PyTorch with learned projections, per-head scaled attention, concatenation, and output projection. |
| [Positional Encoding](https://www.tensortonic.com/research/transformer/transformers-positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement sinusoidal Transformer positional encodings in PyTorch with alternating sine and cosine dimensions. |
| [Tokenization](https://www.tensortonic.com/research/transformer/transformers-tokenization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a word-level Transformer tokenizer with fixed special-token IDs, sorted vocabulary entries, encoding, and decoding. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/tensorix?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
